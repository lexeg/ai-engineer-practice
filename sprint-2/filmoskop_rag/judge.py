"""LLM-судья: faithfulness, answer relevance, correctness.

Две реализации:

    * ``StubJudge`` — заглушка на пересечении слов. Нужна, пока LLM недоступна:
      цепочка оценки работает целиком, но числа грубые и с оценкой модели не
      сравнимы. В отчёте такой прогон помечен ``judge.mode = stub``.
    * ``LLMJudge`` — промпты из урока: шкала 1–5 с описанием каждой оценки для
      faithfulness и relevance (ответ в JSON) и бинарная сверка с эталоном для
      correctness (ответ — одна цифра 0 или 1), ``temperature=0``.

Порог «ниже 4» для faithfulness и «ниже 3» для relevance — из урока.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

from . import config
from .llm import LLMClient, content_words
from .prompts import (
    CORRECTNESS_PROMPT,
    FAITHFULNESS_PROMPT,
    JUDGE_SYSTEM,
    RELEVANCE_PROMPT,
)


@dataclass
class JudgeScore:
    """Оценка одного критерия с обоснованием."""

    score: float
    reason: str = ""


class Judge(Protocol):
    name: str
    mode: str

    def faithfulness(self, answer: str, context: str) -> JudgeScore: ...

    def relevance(self, question: str, answer: str) -> JudgeScore: ...

    def correctness(self, answer: str, gold: str) -> JudgeScore: ...


def _overlap_ratio(source: str, reference: str) -> float:
    """Доля значимых слов ``source``, найденных в ``reference``."""
    # Пересечение значимых слов — грубая замена проверки по смыслу: смысла
    # заглушка не понимает, но ответ, взятый не из контекста, заметит.
    source_words = content_words(source)
    if not source_words:
        return 0.0
    reference_words = content_words(reference)
    return len(source_words & reference_words) / len(source_words)


class StubJudge:
    """Судья-заглушка без LLM: пересечение слов вместо проверки по смыслу.

    Все три метрики урока здесь считаются по словам:
    * faithfulness — какая доля значимых слов ответа есть в контексте;
    * answer relevance — какая доля слов вопроса есть в ответе;
    * correctness — какая доля слов эталона есть в ответе (итог бинарный).

    Слова сравниваются по первым пяти буквам (``content_words``), иначе
    «отменить» и «отмена» считались бы разными словами. Прогон с этим
    судьёй помечен ``mode = "stub"``: его числа предварительные, после
    подключения LLM их нужно пересчитать.
    """

    name = "stub-overlap"
    mode = "stub"

    def faithfulness(self, answer: str, context: str) -> JudgeScore:
        if not answer.strip():
            return JudgeScore(1.0, "пустой ответ")
        normalized = answer.lower().replace("ё", "е")
        if "в базе знаний ответа нет" in normalized:
            # По рубрике урока отказ ничего не утверждает — это 5.
            return JudgeScore(5.0, "ответ-отказ ничего не утверждает")
        ratio = _overlap_ratio(answer, context)
        if ratio >= 0.95:
            return JudgeScore(5.0, f"все значимые слова ответа есть в контексте ({ratio:.2f})")
        if ratio >= 0.85:
            return JudgeScore(4.0, f"почти все слова из контекста ({ratio:.2f})")
        if ratio >= 0.7:
            return JudgeScore(3.0, f"часть слов вне контекста ({ratio:.2f})")
        if ratio >= 0.4:
            return JudgeScore(2.0, f"много слов вне контекста ({ratio:.2f})")
        return JudgeScore(1.0, f"ответ не опирается на контекст ({ratio:.2f})")

    def relevance(self, question: str, answer: str) -> JudgeScore:
        normalized = answer.lower().replace("ё", "е")
        if "в базе знаний ответа нет" in normalized:
            return JudgeScore(1.0, "отказ отвечать")
        ratio = _overlap_ratio(question, answer)
        if ratio >= 0.9:
            return JudgeScore(5.0, f"все слова вопроса отражены ({ratio:.2f})")
        if ratio >= 0.6:
            return JudgeScore(4.0, f"вопрос покрыт в основном ({ratio:.2f})")
        if ratio >= 0.35:
            return JudgeScore(3.0, f"покрыта часть вопроса ({ratio:.2f})")
        if ratio > 0:
            return JudgeScore(2.0, f"тема рядом, ответа нет ({ratio:.2f})")
        return JudgeScore(1.0, "другая тема")

    def correctness(self, answer: str, gold: str) -> JudgeScore:
        normalized_answer = answer.lower().replace("ё", "е")
        # Для gap-запросов эталон — сам отказ: проверяем именно поведение,
        # а не совпадение слов с фактом.
        gold_is_refusal = "ответа нет" in gold.lower() or "отказ" in gold.lower()
        answer_is_refusal = "в базе знаний ответа нет" in normalized_answer
        if gold_is_refusal:
            return JudgeScore(
                1.0 if answer_is_refusal else 0.0,
                "эталон — честный отказ" if answer_is_refusal else "нужен был отказ, а дан ответ",
            )
        if answer_is_refusal:
            return JudgeScore(0.0, "ответ-отказ вместо эталонного факта")
        ratio = _overlap_ratio(gold, answer)
        return JudgeScore(
            1.0 if ratio >= 0.5 else 0.0,
            f"пересечение с эталоном {ratio:.2f}",
        )


class LLMJudge:
    """Судья на реальной модели: промпты и формат ответа из урока.

    Что взято из урока и почему:
    * у каждой оценки шкалы (5/4/3/2/1) есть описание — без него модель
      ставит почти всем 3–4, и метрика перестаёт различать ответы;
    * в JSON поле ``reason`` идёт до ``score``: модель сначала объясняет,
      потом ставит оценку, а не подгоняет объяснение под случайный балл;
    * ``temperature=0``: оценка должна воспроизводиться;
    * faithfulness и relevance отвечают JSON-объектом, correctness — одной
      цифрой; если JSON не разобрался, берём первую цифру 1–5 из текста;
    * faithfulness видит контекст и ответ (без вопроса), relevance — вопрос
      и ответ (без контекста): каждый критерий проверяет только своё.
    """

    name = "llm-judge"
    mode = "api"

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def _ask(self, prompt: str, json_mode: bool = False) -> str:
        """Один вызов судьи; при поддержке провайдера — со строгим JSON-форматом.

        ``response_format`` есть не у всех OpenAI-совместимых серверов (часть
        локальных его игнорирует или отвечает 400), поэтому при ошибке
        повторяем без него — промпт всё равно требует JSON, а парсер умеет
        вытащить объект из текста.
        """
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        if json_mode:
            try:
                return self.llm.complete(
                    messages,
                    temperature=0.0,
                    max_tokens=200,
                    response_format={"type": "json_object"},
                )
            except Exception:  # провайдер не поддерживает response_format — идём без него
                pass
        return self.llm.complete(messages, temperature=0.0, max_tokens=200)

    def _scale(self, prompt: str) -> JudgeScore:
        raw = self._ask(prompt, json_mode=True)
        try:
            payload = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
            score = payload.get("score")
            reason = str(payload.get("reason", "")).strip()
            if type(score) is not int or not 1 <= score <= 5:
                raise ValueError(f"некорректная оценка: {score!r}")
            return JudgeScore(float(score), reason)
        except Exception:
            match = re.search(r"[1-5]", raw)
            return JudgeScore(float(match.group()) if match else float("nan"), "не удалось разобрать JSON судьи")

    def faithfulness(self, answer: str, context: str) -> JudgeScore:
        return self._scale(FAITHFULNESS_PROMPT.format(context=context, answer=answer))

    def relevance(self, question: str, answer: str) -> JudgeScore:
        return self._scale(RELEVANCE_PROMPT.format(question=question, answer=answer))

    def correctness(self, answer: str, gold: str) -> JudgeScore:
        raw = self._ask(CORRECTNESS_PROMPT.format(gold=gold, answer=answer))
        match = re.search(r"[01]", raw)
        return JudgeScore(float(match.group()) if match else float("nan"), raw.strip()[:200])


def get_judge(llm: LLMClient | None = None) -> Judge:
    """Выбрать судью: LLM, если модель доступна, иначе ``StubJudge``."""
    if llm is not None and getattr(llm, "mode", "stub") == "api":
        return LLMJudge(llm)
    if config.LLM_MODE == "api" and config.LLM_BASE_URL and config.LLM_MODEL:
        from .llm import OpenAICompatibleLLM

        return LLMJudge(OpenAICompatibleLLM())
    return StubJudge()

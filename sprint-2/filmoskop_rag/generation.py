"""Полный RAG-пайплайн: вопрос -> retrieval -> промпт -> ответ.

Генератор отвечает только по контексту: в системном промпте есть явная
инструкция отказа, фрагменты пронумерованы, вопрос вынесен отдельным блоком.
Температура всегда 0, чтобы ответы воспроизводились.

Модель видит только то, что нашёл поиск, поэтому качество ответа здесь
зависит от поиска и промпта, а не от «ума» модели (урок «Генерация ответа и
гибридный поиск»).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from . import config
from .llm import LLMClient
from .prompts import build_messages, edge_order
from .retrieval import Retriever

# Виды ответа для подсчёта отказов:
#   * refusal      — ровно согласованная фраза отказа;
#   * soft_refusal — отказ своими словами («… не упоминается во фрагментах»);
#   * answer       — содержательный ответ.
REFUSAL = "refusal"
SOFT_REFUSAL = "soft_refusal"
ANSWER = "answer"

# Мягкий отказ = ссылка на источник + отрицание в первом предложении. Одного
# отрицания мало: в ответе про тарифы «(в «Стандарте» не указано)» — это
# деталь сравнения, а не отказ.
_SOURCE_MARKERS = ("фрагмент", "базе знаний", "базы знаний", "контекст")
_NEGATION_MARKERS = (
    "не упоминается",
    "не упомянут",
    "нет информации",
    "нет сведений",
    "не содержится",
    "не содержат",
    "не указан",
    "отсутству",
    "нет ответа",
    "не описан",
)
_SENTENCE_END = (".", "!", "?", "…", "»", ")", '"')


@dataclass
class Answer:
    """Ответ ассистента вместе с контекстом, на который он опирался."""

    query: str
    text: str
    refused: bool
    hits: list = field(default_factory=list)
    context_texts: list[str] = field(default_factory=list)
    latency_sec: float = 0.0
    mode: str = "dense"
    refusal_kind: str = ANSWER
    truncated: bool = False

    @property
    def doc_ids(self) -> list[int]:
        return [hit.chunk.doc_id for hit in self.hits]

    @property
    def prompt_context(self) -> list[dict]:
        """Фрагменты в том порядке и с той нумерацией, как их видела модель.

        ``build_messages`` переставляет чанки по ``edge_order``, поэтому номер
        фрагмента в промпте ``[n]`` не совпадает с рангом поиска. Для ручного
        разбора сохраняем оба: ``n`` — номер в промпте, ``rank`` — место в выдаче.
        """
        titles = [hit.chunk.title for hit in self.hits] or [""] * len(self.context_texts)
        return [
            {"n": number, "rank": index + 1, "title": titles[index], "text": self.context_texts[index]}
            for number, index in enumerate(edge_order(len(self.context_texts)), start=1)
        ]


def _normalize(text: str) -> str:
    """Нижний регистр, ``ё → е``, без кавычек, лишних пробелов и точки в конце."""
    normalized = " ".join(text.lower().replace("ё", "е").split())
    return normalized.strip(" «»\"'“”.!…")


def is_refusal(text: str) -> bool:
    """Отказ — это ровно согласованная фраза отказа.

    Задание требует согласованную фразу отказа: если система каждый раз
    отказывается по-разному, такой отказ трудно проверить и показать
    пользователю. Поэтому засчитываем только её (регистр, кавычки и точка в
    конце не важны). Отказ своими словами считается отдельно — см.
    ``refusal_kind``.
    """
    return _normalize(text) == _normalize(config.REFUSAL_PHRASE)


def refusal_kind(text: str) -> str:
    """Классифицировать ответ: ``refusal``, ``soft_refusal`` или ``answer``.

    Мягкий отказ — модель сообщает об отсутствии сведений своими словами:
    «Скидка для студентов не упоминается в предоставленных фрагментах».
    Признак — ссылка на источник и отрицание в первом предложении ответа.
    """
    if is_refusal(text):
        return REFUSAL
    normalized = _normalize(text)
    if normalized.startswith(_normalize(config.REFUSAL_PHRASE)):
        return SOFT_REFUSAL  # согласованная фраза, но с пояснениями после неё
    first_sentence = re.split(r"(?<=[.!?…])\s+", normalized, maxsplit=1)[0]
    if any(marker in first_sentence for marker in _SOURCE_MARKERS) and any(
        marker in first_sentence for marker in _NEGATION_MARKERS
    ):
        return SOFT_REFUSAL
    return ANSWER


def looks_truncated(text: str) -> bool:
    """Запасной признак обрыва, если сервер не вернул ``finish_reason``.

    Ответ, который не заканчивается знаком конца предложения, скорее всего
    упёрся в лимит ``max_tokens``. Согласованный отказ сюда не попадает.
    """
    stripped = text.rstrip().rstrip("*").rstrip()
    return bool(stripped) and not is_refusal(stripped) and not stripped.endswith(_SENTENCE_END)


def _was_truncated(llm: LLMClient, text: str) -> bool:
    """Оборван ли ответ: по ``finish_reason`` сервера, иначе по эвристике."""
    finish_reason = getattr(llm, "last_finish_reason", None)
    if finish_reason is not None:
        return finish_reason == "length"
    return looks_truncated(text)


class GroundedGenerator:
    """Связка retriever + LLM: собирает контекст, вызывает модель, проверяет отказ.

    В промпт попадают только найденные чанки, а системная инструкция
    запрещает отвечать «по памяти». Если поиск ничего не вернул, модель не
    вызывается вовсе — сразу возвращаем фразу отказа: так дешевле и надёжнее,
    чем рассчитывать, что модель сама откажется.
    """

    def __init__(self, retriever: Retriever, llm: LLMClient) -> None:
        self.retriever = retriever
        self.llm = llm

    def answer(
        self,
        query: str,
        k: int = config.TOP_K,
        mode: str = "dense",
        threshold: float | None = None,
        max_tokens: int | None = None,
    ) -> Answer:
        """Ответить на вопрос по найденным чанкам или вернуть фразу отказа.

        ``max_tokens`` по умолчанию берётся из конфига; явное значение нужно
        для эксперимента с лимитом длины ответа.
        """
        started = time.perf_counter()
        result = self.retriever.retrieve(query, k=k, mode=mode, threshold=threshold)
        # Пустой поиск — сразу канонический отказ: незачем звать модель,
        # если заземлять ответ не на что.
        if not result.hits:
            return Answer(
                query=query,
                text=config.REFUSAL_PHRASE,
                refused=True,
                hits=[],
                context_texts=[],
                latency_sec=round(time.perf_counter() - started, 4),
                mode=mode,
                refusal_kind=REFUSAL,
            )
        texts = result.texts
        messages = build_messages(query, texts)
        answer_text = self.llm.complete(
            messages,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=max_tokens or config.LLM_MAX_TOKENS,
        )
        return Answer(
            query=query,
            text=answer_text.strip(),
            refused=is_refusal(answer_text),
            hits=result.hits,
            context_texts=texts,
            latency_sec=round(time.perf_counter() - started, 4),
            mode=mode,
            refusal_kind=refusal_kind(answer_text),
            truncated=_was_truncated(self.llm, answer_text),
        )


def answer_with_gold_context(
    query: str,
    gold_texts: list[str],
    llm: LLMClient,
    max_tokens: int | None = None,
) -> Answer:
    """Диагностический прогон: поиск заменён размеченными (золотыми) разделами."""
    started = time.perf_counter()
    messages = build_messages(query, gold_texts)
    answer_text = llm.complete(
        messages,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=max_tokens or config.LLM_MAX_TOKENS,
    )
    return Answer(
        query=query,
        text=answer_text.strip(),
        refused=is_refusal(answer_text),
        hits=[],
        context_texts=gold_texts,
        latency_sec=round(time.perf_counter() - started, 4),
        mode="gold",
        refusal_kind=refusal_kind(answer_text),
        truncated=_was_truncated(llm, answer_text),
    )

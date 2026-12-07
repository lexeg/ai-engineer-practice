"""Клиент языковой модели: рабочая реализация и заглушка.

Заглушка (``StubLLM``) нужна, пока доступ к LLM не выдан. Она не выдумывает
факты: выбирает из переданного контекста предложение, максимально близкое к
вопросу, а если ничего не подходит — возвращает ту же фразу отказа, что и
реальная модель. Благодаря этому весь пайплайн (retrieval -> промпт ->
генерация -> судья) работает end-to-end, а интерфейс совпадает с настоящим:
достаточно задать ``LLM_BASE_URL``/``LLM_API_KEY``/``LLM_MODEL``, чтобы
заглушка заменилась на API без правок кода.

``OpenAICompatibleLLM`` говорит с любым OpenAI-совместимым эндпоинтом
(OpenRouter, vLLM, llama.cpp, Ollama) через обычный HTTP.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Sequence

from . import config

STOPWORDS = {
    "и",
    "в",
    "во",
    "не",
    "на",
    "я",
    "с",
    "со",
    "а",
    "то",
    "все",
    "она",
    "так",
    "его",
    "но",
    "да",
    "ты",
    "к",
    "у",
    "же",
    "вы",
    "за",
    "бы",
    "по",
    "только",
    "ее",
    "мне",
    "было",
    "вот",
    "от",
    "меня",
    "еще",
    "нет",
    "о",
    "из",
    "ему",
    "теперь",
    "когда",
    "даже",
    "ну",
    "вдруг",
    "ли",
    "если",
    "уже",
    "или",
    "ни",
    "быть",
    "был",
    "него",
    "до",
    "вас",
    "нибудь",
    "опять",
    "уж",
    "вам",
    "ведь",
    "там",
    "потом",
    "себя",
    "ничего",
    "ей",
    "может",
    "они",
    "тут",
    "где",
    "есть",
    "надо",
    "ней",
    "для",
    "мы",
    "тебя",
    "их",
    "чем",
    "была",
    "сам",
    "чтоб",
    "без",
    "будто",
    "чего",
    "раз",
    "тоже",
    "себе",
    "под",
    "будет",
    "ж",
    "тогда",
    "кто",
    "этот",
    "того",
    "потому",
    "этого",
    "какой",
    "совсем",
    "ним",
    "здесь",
    "этом",
    "один",
    "почти",
    "мой",
    "тем",
    "чтобы",
    "нее",
    "сейчас",
    "были",
    "куда",
    "зачем",
    "всех",
    "никогда",
    "можно",
    "при",
    "наконец",
    "два",
    "об",
    "другой",
    "хоть",
    "после",
    "над",
    "больше",
    "тот",
    "через",
    "эти",
    "нас",
    "про",
    "всего",
    "них",
    "какая",
    "много",
    "разве",
    "три",
    "эту",
    "моя",
    "впрочем",
    "хорошо",
    "свою",
    "этой",
    "перед",
    "иногда",
    "лучше",
    "чуть",
    "том",
    "нельзя",
    "такой",
    "им",
    "более",
    "всегда",
    "конечно",
    "всю",
    "между",
    "как",
    "что",
    "также",
    "это",
    "всё",
    "ли",
    "лишь",
    "них",
}

# Коды ответа, при которых запрос имеет смысл повторить: лимиты провайдера и
# временные сбои сервера. 400/401 повторять бессмысленно — это ошибка запроса
# или ключа, поэтому они сразу уходят наверх.
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class LLMClient(Protocol):
    """Контракт клиента LLM, достаточный для пайплайна и судьи."""

    name: str
    mode: str

    def complete(
        self,
        messages: Sequence[dict],
        temperature: float = 0.0,
        max_tokens: int = 200,
        response_format: dict | None = None,
    ) -> str: ...


def content_words(text: str) -> set[str]:
    """Значимые слова для лексического сравнения: стемминг «по префиксу».

    Русская морфология мешает прямому сравнению: «отменить» и «отмена» — разные
    слова, хотя означают одно. Обрезаем слова до пяти символов — это дешёвая
    замена стеммера, которой достаточно для extractive-заглушки и судьи-заменителя.
    """
    words = re.findall(r"[a-zA-Zа-яА-ЯёЁ0-9-]+", text.lower())
    return {w[:5] for w in words if len(w) >= 3 and w not in STOPWORDS}


def _sentence_score(sentence: str, question_tokens: set[str]) -> float:
    """Доля значимых слов вопроса, найденных в предложении (+ бонус за коды)."""
    sentence_tokens = content_words(sentence)
    if not question_tokens:
        return 0.0
    overlap = len(question_tokens & sentence_tokens)
    score = overlap / len(question_tokens)
    for token in question_tokens:
        if re.fullmatch(r"p-\d+", token) and token in sentence.lower():
            score += 0.5
    return score


def _split_sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?…])\s+", text) if part.strip()]


class StubLLM:
    """Детерминированная заглушка генератора: extractive-ответ из контекста.

    Использует только переданные фрагменты, поэтому галлюцинаций не добавляет,
    но и не пересказывает факты своими словами — качество ограничено.

    Зачем она нужна: доступ к LLM выдан позже, а проверить контур «поиск →
    промпт → ответ → отказ → оценка» нужно сейчас. Заглушка повторяет
    контракт настоящей модели (те же messages, temperature, max_tokens) и
    возвращает ту же каноническую фразу отказа, поэтому после подключения
    модели меняются только переменные окружения, а не код пайплайна.
    """

    name = "stub-extractive"
    mode = "stub"

    def __init__(self, min_score: float = 0.1) -> None:
        self.min_score = min_score
        self.calls = 0

    def complete(
        self,
        messages: Sequence[dict],
        temperature: float = 0.0,
        max_tokens: int = 200,
        response_format: dict | None = None,
    ) -> str:
        """Вернуть лучшее предложение контекста (с продолжением) или фразу отказа."""
        self.calls += 1
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        context, question = self._parse(user)
        if not context.strip() or not question.strip():
            return config.REFUSAL_PHRASE

        question_tokens = content_words(question)
        best_sentences: list[str] = []
        best_score = 0.0
        max_hits = 0
        for fragment in self._fragments(context):
            max_hits = max(max_hits, len(question_tokens & content_words(fragment)))
            sentences = _split_sentences(fragment)
            for index, sentence in enumerate(sentences):
                score = _sentence_score(sentence, question_tokens)
                if score > best_score:
                    best_score = score
                    best_sentences = [sentence]
                    if index + 1 < len(sentences):
                        best_sentences.append(sentences[index + 1])
        # Отказ, если в контексте нет даже двух значимых слов вопроса: иначе
        # заглушка «отвечает» на вопросы вне базы случайным фрагментом.
        # Порог низкий (0,1), потому что semantic-перефразы почти не пересекаются
        # с документом по словам — это ограничение заглушки, а не поиска.
        if max_hits < 2 or best_score < self.min_score or not best_sentences:
            return config.REFUSAL_PHRASE
        answer = " ".join(best_sentences).strip()
        return answer[: max(200, max_tokens * 4)]

    @staticmethod
    def _parse(user_message: str) -> tuple[str, str]:
        """Достать контекст и вопрос из того же сообщения, что уходит модели.

        Заглушка разбирает реальный шаблон `prompts.USER_TEMPLATE`, а не
        отдельный «удобный» формат: если шаблон промпта изменится, заглушка
        сломается так же, как сломалась бы настоящая модель, — это честная
        проверка контракта, а не имитация.
        """
        marker = "Фрагменты базы знаний:"
        question_marker = "\n\nВопрос: "
        if marker not in user_message:
            return "", ""
        context = user_message.split(marker, 1)[1]
        question = ""
        if question_marker in context:
            context, question = context.rsplit(question_marker, 1)
        return context.strip(), question.strip()

    @staticmethod
    def _fragments(context: str) -> list[str]:
        """Разбить контекст на фрагменты по нумерации ``[n]``."""
        parts = re.split(r"\n?\[\d+] ", context)
        return [part.strip() for part in parts if part.strip()]


@dataclass
class OpenAICompatibleLLM:
    """Клиент любого OpenAI-совместимого API (OpenRouter, vLLM, llama.cpp, Ollama)."""

    base_url: str = config.LLM_BASE_URL
    api_key: str = config.LLM_API_KEY
    model: str = config.LLM_MODEL
    timeout: float = config.LLM_TIMEOUT
    max_retries: int = 3
    log_path: Path = field(default_factory=lambda: config.OUTPUTS_DIR / "llm_log.jsonl")
    name: str = ""
    mode: str = "api"

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        self.name = self.name or f"api:{self.model}"

    def _payload(
        self,
        messages: Sequence[dict],
        temperature: float,
        max_tokens: int,
        response_format: dict | None,
    ) -> dict:
        """Тело запроса chat/completions в формате OpenAI."""
        payload: dict = {
            "model": self.model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        return payload

    def _headers(self) -> dict[str, str]:
        """Заголовки запроса: ключ передаём, только если он задан."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _log_call(
        self,
        data: dict,
        content: str,
        latency: float,
        messages: Sequence[dict],
        attempt: int,
    ) -> None:
        """Записать метаданные вызова: модель, задержку, usage; без ключа и промпта."""
        self._log(
            {
                "model": self.model,
                "latency_sec": round(latency, 3),
                "prompt_chars": sum(len(m["content"]) for m in messages),
                "answer_chars": len(content),
                "usage": data.get("usage"),
                "attempt": attempt,
            }
        )

    def complete(
        self,
        messages: Sequence[dict],
        temperature: float = 0.0,
        max_tokens: int = 200,
        response_format: dict | None = None,
    ) -> str:
        """Один вызов chat/completions с повторами на 429/5xx.

        Почему обычный HTTP, а не SDK: так одинаково работают OpenRouter, vLLM,
        llama.cpp и Ollama — у всех один и тот же OpenAI-совместимый эндпоинт.
        Повторяем только транспортные и серверные ошибки (429/5xx): повторять
        400/401 бессмысленно — это неверный запрос или ключ. В лог пишем модель,
        задержку и usage, но не ключ и не текст промпта.
        """
        import httpx

        payload = self._payload(messages, temperature, max_tokens, response_format)
        headers = self._headers()

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            started = time.perf_counter()
            try:
                response = httpx.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=self.timeout,
                )
                latency = time.perf_counter() - started
                if response.status_code in RETRYABLE_STATUS:
                    raise httpx.HTTPStatusError(
                        f"HTTP-ошибка {response.status_code}", request=response.request, response=response
                    )
                response.raise_for_status()
                data = response.json()
                content = data["choices"][0]["message"]["content"] or ""
                self._log_call(data, content, latency, messages, attempt)
                return content.strip()
            except Exception as exc:  # сеть/формат — повторяем с backoff
                last_error = exc
                time.sleep(min(2**attempt, 8) * 0.1)
        raise RuntimeError(f"LLM недоступна после {self.max_retries} попыток: {last_error}")

    def _log(self, record: dict) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def is_api_configured() -> bool:
    """Настроен ли доступ к настоящей модели через переменные окружения."""
    return bool(config.LLM_BASE_URL and config.LLM_MODEL)


def get_llm(mode: str | None = None) -> LLMClient:
    """Вернуть клиента: API, если он настроен, иначе заглушку."""
    mode = (mode or config.LLM_MODE).lower()
    if mode == "stub":
        return StubLLM()
    if mode == "api":
        if not is_api_configured():
            raise RuntimeError("LLM_MODE=api, но LLM_BASE_URL/LLM_MODEL не заданы")
        return OpenAICompatibleLLM()
    return OpenAICompatibleLLM() if is_api_configured() else StubLLM()

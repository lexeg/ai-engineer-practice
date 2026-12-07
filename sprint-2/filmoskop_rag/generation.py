"""Полный RAG-пайплайн: вопрос -> retrieval -> промпт -> ответ.

Генератор заземлён на контексте: в системном промпте есть явная инструкция
отказа, контекст пронумерован, вопрос вынесен отдельным блоком. Температура
всегда 0 — воспроизводимость важнее «творчества».

Это реализация урока «Генерация ответа и гибридный поиск»: генерация не
сильнее поиска (модель видит только то, что нашёл retrieval), поэтому все
приёмы качества здесь — про дисциплину промпта, а не про «ум» модели.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import config
from .llm import LLMClient
from .prompts import build_messages
from .retrieval import Retriever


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

    @property
    def doc_ids(self) -> list[int]:
        return [hit.chunk.doc_id for hit in self.hits]


def is_refusal(text: str) -> bool:
    """Отказ распознаётся по канонической фразе (и близким формулировкам).

    Урок требует «согласованную фразу отказа»: если система отказывается
    каждый раз по-разному, это нельзя ни проверить судьёй, ни показать
    пользователю как осознанное поведение. Поэтому фраза одна, а список
    маркеров покрывает лишь перестановки слов, которые допускает модель.
    """
    normalized = " ".join(text.lower().replace("ё", "е").split())
    markers = (
        "в базе знаний ответа нет",
        "в базе знаний нет ответа",
        "ответа в базе знаний нет",
        "нет информации в базе",
        # Модель иногда пересказывает отказ вместо канонической фразы:
        # «в предоставленных фрагментах нет информации…». Смысл тот же,
        # поэтому распознаём и такие формулировки, иначе метрика отказов
        # занижается из-за формы, а не из-за поведения.
        "нет информации",
        "не содержится",
        "не указано",
        "отсутствует",
    )
    return any(marker in normalized for marker in markers)


class GroundedGenerator:
    """Связка retriever + LLM: собирает контекст, вызывает модель, проверяет отказ.

    Заземление обеспечивается не моделью, а контрактом: в промпт попадают
    только найденные чанки, а системная инструкция запрещает отвечать по
    «памяти». Если поиск не вернул ничего, модель вообще не вызывается —
    сразу канонический отказ. Это дешевле и надёжнее, чем надеяться, что
    модель сама догадается промолчать.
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
    ) -> Answer:
        """Ответить на вопрос по найденным чанкам (или честно отказаться)."""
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
            )
        texts = result.texts
        messages = build_messages(query, texts)
        answer_text = self.llm.complete(messages, temperature=config.LLM_TEMPERATURE, max_tokens=config.LLM_MAX_TOKENS)
        return Answer(
            query=query,
            text=answer_text.strip(),
            refused=is_refusal(answer_text),
            hits=result.hits,
            context_texts=texts,
            latency_sec=round(time.perf_counter() - started, 4),
            mode=mode,
        )


def answer_with_gold_context(query: str, gold_texts: list[str], llm: LLMClient) -> Answer:
    """Диагностический прогон: поиск заменён размеченными (золотыми) разделами."""
    started = time.perf_counter()
    messages = build_messages(query, gold_texts)
    answer_text = llm.complete(messages, temperature=config.LLM_TEMPERATURE, max_tokens=config.LLM_MAX_TOKENS)
    return Answer(
        query=query,
        text=answer_text.strip(),
        refused=is_refusal(answer_text),
        hits=[],
        context_texts=gold_texts,
        latency_sec=round(time.perf_counter() - started, 4),
        mode="gold",
    )

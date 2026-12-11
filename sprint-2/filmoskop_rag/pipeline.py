"""Функции отдельных этапов: от сырого датасета до ответов и метрик.

Порядок функций повторяет этапы задания: аудит -> чанкинг ->
эмбеддинги/индекс -> retrieval -> генерация -> оценка. Полный прогон и
сборку ``outputs/report.json`` делает ``run.run_all``; Jupyter Notebook и
CLI вызывают его, а отдельные функции отсюда — для примеров и проверок.
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config, data, evaluation, generation
from .chunking import Chunk, build_chunks, chunking_report
from .embeddings import E5Embedder, HashingEmbedder, embed_passages_cached
from .index import VectorIndex
from .judge import get_judge
from .llm import get_llm
from .retrieval import BM25, Retriever, calibrate_threshold, similarity_distribution


@dataclass
class Corpus:
    """Очищенный корпус и связка «раздел -> alias-группа»."""

    docs: list[data.Document]
    dropped: list[dict]
    aliases: dict[int, int]
    raw_docs: list[dict]
    queries: list[dict]
    audit_before: dict
    audit_after: dict
    examples: list[dict] = field(default_factory=list)

    @property
    def alive(self) -> list[data.Document]:
        return [doc for doc in self.docs if not doc.flags.get("dropped")]

    def doc_by_id(self, doc_id: int) -> data.Document | None:
        return next((doc for doc in self.docs if doc.doc_id == doc_id), None)


@dataclass
class Experiment:
    """Один вариант нарезки/поиска с готовым индексом."""

    strategy: str
    chunks: list[Chunk]
    vectors: np.ndarray
    index: VectorIndex
    bm25: BM25
    report: dict


def prepare_corpus(include_archive: bool = False) -> Corpus:
    """Загрузить датасет, измерить дефекты, очистить и измерить снова.

    До и после очистки корпус меряется одной функцией ``audit_corpus``:
    только так «было → стало» можно сравнивать между собой.
    """
    raw_docs, queries = data.load_raw_dataset(config.DATASET_PATH)
    audit_before = data.audit_corpus(raw_docs)
    docs, dropped, aliases = data.build_corpus(raw_docs, include_archive=include_archive)
    cleaned_for_audit = [
        {"doc_id": d.doc_id, "title": d.title, "category": d.category, "format": d.format, "raw": d.text}
        for d in docs
        if not d.flags.get("dropped")
    ]
    audit_after = data.audit_corpus(cleaned_for_audit)
    audit_after["dropped_docs"] = len(dropped)
    audit_after["n_docs"] = len(cleaned_for_audit)
    return Corpus(
        docs=docs,
        dropped=dropped,
        aliases=aliases,
        raw_docs=raw_docs,
        queries=queries,
        audit_before=audit_before,
        audit_after=audit_after,
        examples=data.cleaning_examples(docs),
    )


def build_experiment(corpus: Corpus, strategy: str, embedder=None, use_cache: bool = True) -> Experiment:
    """Нарезать корпус стратегией, посчитать эмбеддинги и собрать индекс.

    Эмбеддинги кэшируются по хэшу текстов и имени модели, чтобы не гонять все
    чанки через e5-base при каждом прогоне. Если изменится текст хотя бы
    одного чанка, хэш изменится и векторы пересчитаются сами.
    """
    # В индекс идут все живые разделы, включая alias-дубли: retrieval
    # схлопывает их в один слот по alias_group, поэтому контекст не дублируется,
    # но запрос может совпасть с более подходящей формулировкой статьи.
    chunks = build_chunks(corpus.docs, strategy=strategy)
    embedder = embedder or E5Embedder()
    vectors = embed_passages_cached(embedder, [chunk.text for chunk in chunks], use_cache=use_cache)
    index = VectorIndex(chunks, vectors)
    bm25 = BM25(chunks)
    return Experiment(
        strategy=strategy,
        chunks=chunks,
        vectors=vectors,
        index=index,
        bm25=bm25,
        report=chunking_report(chunks, strategy),
    )


def make_retriever(experiment: Experiment, embedder, threshold: float = 0.0, reranker=None) -> Retriever:
    """Собрать retriever для эксперимента."""
    return Retriever(
        index=experiment.index,
        bm25=experiment.bm25,
        embedder=embedder,
        threshold=threshold,
        reranker=reranker,
    )


def compare_chunking(corpus: Corpus, experiments: dict[str, Experiment], embedder) -> dict:
    """Сравнить стратегии на одних и тех же запросах и метриках.

    Обе стратегии проверяются одинаковым плотным поиском без реранкера и
    порога, чтобы разница в recall@5 объяснялась только нарезкой.
    """
    comparison = {}
    for strategy, experiment in experiments.items():
        retriever = make_retriever(experiment, embedder)
        metrics = evaluation.evaluate_retrieval(retriever, corpus.queries, corpus.aliases, mode="dense")
        comparison[strategy] = {
            "chunks": experiment.report,
            "retrieval": {k: v for k, v in metrics.items() if k != "rows"},
        }
    return comparison


def calibrate(corpus: Corpus, retriever: Retriever) -> dict:
    """Снять распределение сходств и подобрать порог отсечения."""
    distribution = similarity_distribution(retriever, corpus.queries)
    choice = calibrate_threshold(distribution)
    return {"distribution": {k: v for k, v in distribution.items() if not k.endswith("_values")}, "choice": choice, "raw": distribution}


def metadata_filter_demo(retriever: Retriever, query: str, category: str = config.CATEGORY_FILTER_DEMO) -> dict:
    """Показать фильтрацию по метаданным: только одна категория."""
    unfiltered = retriever.retrieve(query, k=5, mode="dense")
    filtered = retriever.retrieve(query, k=5, mode="dense", category=category)
    return {
        "query": query,
        "category": category,
        "without_filter": [
            {"title": hit.chunk.title, "category": hit.chunk.category, "score": round(hit.score, 4)}
            for hit in unfiltered.hits
        ],
        "with_filter": [
            {"title": hit.chunk.title, "category": hit.chunk.category, "score": round(hit.score, 4)}
            for hit in filtered.hits
        ],
    }


def run_answers(
    retriever: Retriever,
    queries: list[dict],
    llm,
    mode: str = "dense",
    threshold: float = 0.0,
    k: int = config.TOP_K,
    max_tokens: int | None = None,
) -> list[generation.Answer]:
    """Прогнать генерацию по всем запросам (``max_tokens=None`` — лимит из конфига)."""
    pipeline = generation.GroundedGenerator(retriever, llm)
    return [
        pipeline.answer(query["query"], k=k, mode=mode, threshold=threshold, max_tokens=max_tokens)
        for query in queries
    ]


def run_gold_answers(
    corpus: Corpus,
    queries: list[dict],
    llm,
    max_tokens: int | None = None,
) -> list[generation.Answer]:
    """Диагностический прогон с золотым контекстом (поиск заменён разметкой)."""
    answers = []
    for query in queries:
        if not query["relevant_docs"]:
            gold_texts = []
        else:
            gold_texts = [
                corpus.doc_by_id(doc_id).text
                for doc_id in query["relevant_docs"]
                if corpus.doc_by_id(doc_id) is not None and not corpus.doc_by_id(doc_id).flags.get("dropped")
            ]
        if not gold_texts:
            answers.append(
                generation.Answer(
                    query=query["query"],
                    text=config.REFUSAL_PHRASE,
                    refused=True,
                    hits=[],
                    context_texts=[],
                    mode="gold",
                    refusal_kind=generation.REFUSAL,
                )
            )
            continue
        answers.append(generation.answer_with_gold_context(query["query"], gold_texts, llm, max_tokens=max_tokens))
    return answers


def environment_info() -> dict:
    """Окружение прогона: версия Python, платформа, время запуска и версии numpy, torch, sentence-transformers, faiss."""
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    for module_name in ("numpy", "torch", "sentence_transformers", "faiss"):
        try:
            module = __import__(module_name)
            info[module_name] = getattr(module, "__version__", "unknown")
        except Exception:
            info[module_name] = "not installed"
    return info


def write_json(path: Path, payload: dict) -> None:
    """Атомарно записать JSON (без «полузаписанных» файлов)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)

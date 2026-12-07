"""Оркестрация проекта: от сырого датасета до сводного отчёта.

Функции модуля соответствуют этапам задания, поэтому их же вызывает Jupyter Notebook:
аудит -> чанкинг -> эмбеддинги/индекс -> retrieval -> улучшение -> генерация ->
оценка -> диагностика. ``run_all`` собирает всё в один отчёт для
``outputs/report.json``.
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

    Ключевой принцип задания: аудит и очистка меряются **одними и теми же**
    эвристиками. Поэтому audit_before и audit_after считаются одной функцией
    ``audit_corpus`` на сырых и очищенных текстах — иначе «стало лучше» было
    бы нечем подтвердить.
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

    Эмбеддинги кэшируются по хэшу текстов и имени модели: пересчёт после
    правки кода не должен заново гонять 146 чанков через e5-base. Кэш
    инвалидируется сам, если изменился хоть один текст чанка, — это важно,
    потому что мы правили нормализацию заголовков и должны были пересчитать
    векторы именно для затронутых чанков.
    """
    # В индекс идут только канонические представители alias-групп:
    # иначе почти-дубль займёт второе место в top-K и вытеснит другой раздел.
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
    """Сравнить стратегии на одном наборе запросов и одних метриках.

    Задание требует именно этого: обе стратегии проверяются одинаковым
    плотным поиском без реранкера и порога, чтобы разница в recall@5
    объяснялась нарезкой, а не другими улучшениями.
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


def run_answers(retriever: Retriever, queries: list[dict], llm, mode: str = "dense", threshold: float = 0.0, k: int = config.TOP_K) -> list[generation.Answer]:
    """Прогнать генерацию по всем запросам."""
    pipeline = generation.GroundedGenerator(retriever, llm)
    return [pipeline.answer(query["query"], k=k, mode=mode, threshold=threshold) for query in queries]


def run_gold_answers(corpus: Corpus, queries: list[dict], llm) -> list[generation.Answer]:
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
                )
            )
            continue
        answers.append(generation.answer_with_gold_context(query["query"], gold_texts, llm))
    return answers


def environment_info() -> dict:
    """Окружение прогона: версии, платформа, бэкенд индекса."""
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

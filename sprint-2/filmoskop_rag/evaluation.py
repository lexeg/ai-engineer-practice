"""Метрики retrieval и генерации, сводный профиль и парный бутстрап.

Метрики поиска считаются по разделам, а не по чанкам: разметка
``relevant_docs`` ссылается на разделы, поэтому раздел учитывается один раз,
даже если в выдачу попали два его чанка. Статьи одной alias-группы считаются
одним разделом, чтобы один факт не засчитывался дважды.

Формулы — из урока «Метрики retrieval»:

    precision@K = |H| / K
    recall@K    = |H| / |R|
    RR          = 1 / r1,  MRR = mean(RR)

Метрики генерации — из урока «Метрики генерации и LLM-as-judge»:
faithfulness и answer relevance по шкале 1–5, correctness бинарно.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import config
from .generation import ANSWER, SOFT_REFUSAL, Answer
from .judge import Judge
from .retrieval import RetrievalResult


def _mean(values: list[float]) -> float:
    """Среднее с округлением до 4 знаков; для пустого списка — 0,0."""
    return round(float(np.mean(values)), 4) if values else 0.0


def _nanmean(values: list[float]) -> float:
    """Среднее без учёта NaN: судья может не вернуть оценку по одному ответу."""
    return round(float(np.nanmean(values)), 4) if values else 0.0


# --- Метрики retrieval --------------------------------------------------------


def _unique_docs(hits, alias_of: dict[int, int]) -> list[int]:
    """Уникальные канонические разделы в порядке появления в выдаче.

    Один раздел — одна позиция: два чанка одной статьи не должны
    считаться двумя релевантными разделами.
    """
    docs: list[int] = []
    for hit in hits:
        doc = alias_of.get(hit.chunk.doc_id, hit.chunk.doc_id)
        if doc not in docs:
            docs.append(doc)
    return docs


def retrieval_row(
    result: RetrievalResult,
    query: dict,
    alias_of: dict[int, int],
    k: int = config.TOP_K,
    got_docs: list[int] | None = None,
) -> dict:
    """Метрики одного запроса на уровне разделов.

    Формулы урока «Метрики retrieval»:
        precision@K = |H| / K,  recall@K = |H| / |R|,  RR = 1 / r1.
    Разметка дана по разделам, а поиск возвращает чанки, поэтому сначала
    top-K чанков переводим в уникальные разделы (``_unique_docs``) и только
    потом сравниваем с ``relevant_docs``. Делитель precision всегда K, даже
    если найдено меньше K разделов.

    ``got_docs`` — уже посчитанный список разделов: его передаёт
    ``evaluate_retrieval``, который по тому же списку строит кривую recall@K.

    Заодно считаем верхнюю границу precision: при одном релевантном разделе
    и K=5 precision@5 не может быть больше 0,2, и без этой границы число
    трудно оценить.
    """
    unique = _unique_docs(result.hits, alias_of) if got_docs is None else got_docs
    got_docs = unique[:k]
    relevant = {alias_of.get(doc, doc) for doc in query["relevant_docs"]}
    hits = [doc for doc in got_docs if doc in relevant]
    rr = 0.0
    for rank, doc in enumerate(got_docs, start=1):
        if doc in relevant:
            rr = 1.0 / rank
            break
    precision = len(hits) / k if k else 0.0
    recall = len(hits) / len(relevant) if relevant else 0.0
    return {
        "query": query["query"],
        "kind": query["kind"],
        "relevant_docs": sorted(relevant),
        "got_docs": got_docs,
        "n_relevant": len(relevant),
        "precision@5": round(precision, 4),
        "recall@5": round(recall, 4),
        "rr": round(rr, 4),
        "hit": bool(hits),
        "full_coverage": bool(relevant) and set(relevant) <= set(got_docs),
        "precision_ceiling": round(min(len(relevant), k) / k, 4) if relevant else 0.0,
        "n_hits_raw": len(result.hits),
        "top_score": round(result.hits[0].score, 4) if result.hits else 0.0,
    }


def evaluate_retrieval(
    retriever,
    queries: list[dict],
    alias_of: dict[int, int],
    k: int = config.TOP_K,
    mode: str = "dense",
    threshold: float = 0.0,
    k_curve: tuple[int, ...] = (1, 3, 5, 10, 20),
) -> dict:
    """Прогнать поиск по всем запросам и посчитать метрики и кривую recall@K.

    Gap-запросы в retrieval-метрики не входят (их оценивают на генерации):
    иначе они автоматически давали бы нули и занижали средние. Кривая
    recall@K строится на тех же запросах с ответом — именно она показывает,
    «не находим» или «находим, но низко».
    """
    max_k = max(max(k_curve), k)
    rows: list[dict] = []
    curve_hits: dict[int, list[float]] = {kk: [] for kk in k_curve}

    for query in queries:
        result = retriever.retrieve(query["query"], k=max_k, mode=mode, threshold=threshold)
        docs = _unique_docs(result.hits, alias_of)
        row = retrieval_row(result, query, alias_of, k=k, got_docs=docs)
        rows.append(row)
        if row["n_relevant"] == 0:
            continue  # кривая recall@K считается только по запросам с ответом в базе
        relevant = set(row["relevant_docs"])
        for kk in k_curve:
            curve_hits[kk].append(len([d for d in docs[:kk] if d in relevant]) / len(relevant))

    answerable = [row for row in rows if row["n_relevant"] > 0]
    gap = [row for row in rows if row["n_relevant"] == 0]
    overall = {
        "n_queries": len(rows),
        "n_answerable": len(answerable),
        "precision@5": _mean([r["precision@5"] for r in answerable]),
        "precision_ceiling@5": _mean([r["precision_ceiling"] for r in answerable]),
        "recall@5": _mean([r["recall@5"] for r in answerable]),
        "mrr": _mean([r["rr"] for r in answerable]),
        "hit_rate": _mean([r["hit"] for r in answerable]),
        "full_coverage_rate": _mean([r["full_coverage"] for r in answerable]),
        "empty_result_rate": _mean([r["n_hits_raw"] == 0 for r in rows]),
        "gap_max_score_mean": _mean([r["top_score"] for r in gap]),
    }
    by_kind = _by_kind(rows, ["precision@5", "recall@5", "rr", "hit", "full_coverage"])
    curve = {str(kk): _mean(values) for kk, values in curve_hits.items()}
    return {
        "mode": mode,
        "threshold": round(threshold, 4),
        "k": k,
        "overall": overall,
        "by_kind": by_kind,
        "recall_curve": curve,
        "rows": rows,
    }


def _by_kind(rows: list[dict], fields: list[str]) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["kind"]].append(row)
    result = {}
    for kind, items in grouped.items():
        entry = {"n": len(items)}
        for field in fields:
            entry[field] = _mean([float(item[field]) for item in items])
        result[kind] = entry
    return dict(sorted(result.items()))


# --- Метрики генерации --------------------------------------------------------


def evaluate_answers(
    answers: list[Answer],
    queries: list[dict],
    judge: Judge,
    retrieval_rows: list[dict] | None = None,
) -> dict:
    """Оценить ответы судьёй и собрать сводный профиль по запросам."""
    rows: list[dict] = []
    for answer, query in zip(answers, queries):
        context = "\n".join(answer.context_texts)
        faith = judge.faithfulness(answer.text, context)
        relevance = judge.relevance(query["query"], answer.text)
        correctness = judge.correctness(answer.text, query["gold"])
        row = {
            "query": query["query"],
            "kind": query["kind"],
            "gold": query["gold"],
            "answer": answer.text,
            "refused": answer.refused,
            "refusal_kind": answer.refusal_kind,
            "truncated": answer.truncated,
            "in_base": bool(query["relevant_docs"]),
            "faithfulness": faith.score,
            "faithfulness_reason": faith.reason,
            "relevance": relevance.score,
            "relevance_reason": relevance.reason,
            "correctness": correctness.score,
            "correctness_reason": correctness.reason,
            "latency_sec": answer.latency_sec,
            "n_context": len(answer.context_texts),
            "context_titles": [hit.chunk.title for hit in answer.hits],
            "context_doc_ids": answer.doc_ids,
            # Полные фрагменты в порядке промпта: ручной разбор сравнивает ответ
            # ровно с тем, что видела модель, а не с повторным поиском.
            "context": answer.prompt_context,
        }
        if retrieval_rows is not None:
            retrieval = retrieval_rows[len(rows)]
            row.update(
                {
                    "recall@5": retrieval["recall@5"],
                    "precision@5": retrieval["precision@5"],
                    "rr": retrieval["rr"],
                    "full_coverage": retrieval["full_coverage"],
                }
            )
        rows.append(row)

    answerable = [r for r in rows if r["in_base"]]
    gap = [r for r in rows if not r["in_base"]]
    overall = {
        "n_queries": len(rows),
        "correctness": _mean([r["correctness"] for r in rows]),
        "faithfulness": _nanmean([r["faithfulness"] for r in rows]),
        "answer_relevance": _nanmean([r["relevance"] for r in rows]),
        "faithfulness_below_4": int(sum(1 for r in rows if r["faithfulness"] < config.FAITHFULNESS_THRESHOLD)),
        "relevance_below_3": int(sum(1 for r in rows if r["relevance"] < config.RELEVANCE_THRESHOLD)),
        "refusals": int(sum(1 for r in rows if r["refused"])),
        "proper_refusals": int(sum(1 for r in gap if r["refused"])),
        "false_refusals": int(sum(1 for r in answerable if r["refused"])),
        # Отказ своими словами считается отдельно: по смыслу это отказ, но не
        # согласованная фраза, которую требует задание.
        "soft_refusals": _count_kind(rows, SOFT_REFUSAL),
        "gap_soft_refusals": _count_kind(gap, SOFT_REFUSAL),
        "gap_answered": _count_kind(gap, ANSWER),
        "truncated": int(sum(1 for r in rows if r["truncated"])),
        "gap_correctness": _mean([r["correctness"] for r in gap]),
        "answerable_correctness": _mean([r["correctness"] for r in answerable]),
        "avg_latency_sec": _mean([r["latency_sec"] for r in rows]),
    }
    by_kind = {}
    for kind in config.QUERY_KINDS:
        items = [r for r in rows if r["kind"] == kind]
        if not items:
            continue
        by_kind[kind] = {
            "n": len(items),
            "correctness": _mean([r["correctness"] for r in items]),
            "faithfulness": _nanmean([r["faithfulness"] for r in items]),
            "answer_relevance": _nanmean([r["relevance"] for r in items]),
            "refusals": int(sum(1 for r in items if r["refused"])),
            "soft_refusals": _count_kind(items, SOFT_REFUSAL),
            "truncated": int(sum(1 for r in items if r["truncated"])),
        }
    return {"overall": overall, "by_kind": by_kind, "rows": rows}


def _count_kind(rows: list[dict], kind: str) -> int:
    """Сколько ответов данного вида (``refusal`` / ``soft_refusal`` / ``answer``)."""
    return int(sum(1 for r in rows if r["refusal_kind"] == kind))


# --- Диагностика --------------------------------------------------------------


def diagnose(row: dict) -> str:
    """Связать наблюдаемую проблему с участком пайплайна (матрица диагнозов).

    Порядок проверок взят из урока и важен: сначала — есть ли ответ в базе,
    затем — дошёл ли нужный раздел до промпта, и только при полном контексте
    низкая оценка указывает на генерацию. При другом порядке ошибка поиска
    выглядела бы как ошибка модели.
    """
    if not row["in_base"]:
        if row["refused"]:
            return "пробел в данных, отказ уместен"
        if row.get("refusal_kind") == SOFT_REFUSAL:
            return "пробел в данных, отказ без согласованной фразы"
        return "пробел в данных + ошибка генерации"
    if row.get("full_coverage") is False:
        if row["faithfulness"] < config.FAITHFULNESS_THRESHOLD:
            return "неполный retrieval + галлюцинация генератора"
        if row["relevance"] < config.RELEVANCE_THRESHOLD:
            return "неполный retrieval + нерелевантный ответ"
        return "неполный retrieval; метрики генерации не заметили ошибку"
    if row["faithfulness"] < config.FAITHFULNESS_THRESHOLD:
        return "ошибка генерации: галлюцинация при полном контексте"
    if row["relevance"] < config.RELEVANCE_THRESHOLD:
        return "ошибка генерации: нерелевантный ответ или ложный отказ"
    if row["correctness"] == 0:
        return "контекст верный, но ответ не передаёт факт: чанкинг/данные"
    return "наблюдаемой проблемы нет"


def worst_queries(rows: list[dict], n: int = 8) -> list[dict]:
    """Худшие запросы для ручного разбора.

    Сортировка: сначала неверные ответы, среди них — с более высокой
    faithfulness (модель следовала контексту, а ответ всё равно неверный),
    затем с меньшим recall@5. Полные тексты фрагментов в отчёт не
    копируются — они есть в ``answers.jsonl``.
    """
    ranked = sorted(
        rows,
        key=lambda r: (
            r["correctness"],
            -r.get("faithfulness", 0),
            r.get("recall@5", 0),
        ),
    )
    return [{k: v for k, v in row.items() if k != "context"} for row in ranked[:n]]


# --- Парный бутстрап ----------------------------------------------------------


def bootstrap_ci(before: list[float], after: list[float], n_boot: int = config.BOOTSTRAP_ROUNDS, seed: int = config.SEED) -> dict:
    """95%-й доверительный интервал разницы (парный бутстрап, 10 000 итераций).

    Бутстрап парный, потому что сравниваем ответы на одних и тех же запросах:
    разница считается по каждому запросу (after − before), а не как разность
    двух средних, и разброс между запросами в неё не попадает. Процедура из
    урока «Итоговый анализ»: 10 000 выборок с возвращением, перцентили 2,5 и
    97,5. Если ноль внутри интервала, улучшение не доказано; на 66 запросах
    так бывает часто, и в выводах это нужно указывать.
    """
    diff = np.array(after, dtype=float) - np.array(before, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "mean_delta": round(float(diff.mean()), 4),
        "ci_low": round(float(np.percentile(means, 2.5)), 4),
        "ci_high": round(float(np.percentile(means, 97.5)), 4),
        "significant": bool(np.percentile(means, 2.5) > 0),
        "n_pairs": len(diff),
    }


def swap_counts(before: list[float], after: list[float]) -> dict:
    """Сколько запросов починили и сколько сломали (средняя дельта это прячет)."""
    fixed = sum(1 for b, a in zip(before, after) if b == 0 and a == 1)
    broken = sum(1 for b, a in zip(before, after) if b == 1 and a == 0)
    return {"fixed": fixed, "broken": broken}

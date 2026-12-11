"""Полный прогон проекта: все шесть этапов и сборка отчёта.

Jupyter Notebook и CLI вызывают один и тот же ``run_all``, поэтому числа в
выводах ячеек, README и ``outputs/report.json`` совпадают. Jupyter Notebook
вызывает его один раз, получает ``RunResult`` со всеми результатами и дальше
разбирает их по этапам.

Порядок секций повторяет задание:
    1. аудит и очистка корпуса;
    2. две стратегии чанкинга и их сравнение;
    3. индекс, порог, baseline-метрики;
    4. диагноз и улучшение retrieval (реранкер/гибрид);
    5. генерация ответов;
    6. оценка судьёй, профиль, золотой контекст, эксперимент с длиной ответа, вердикт.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config, data, evaluation, generation, pipeline
from .judge import get_judge
from .llm import get_llm
from .prompts import SYSTEM_PROMPT


@dataclass
class RunResult:
    """Всё, что нужно ячейкам Jupyter Notebook: отчёт, корпус, модели, метрики и строки по запросам."""

    report: dict
    corpus: pipeline.Corpus
    experiments: dict
    chosen: pipeline.Experiment
    retriever: object
    threshold: float
    comparison: dict
    calibration: dict
    baseline: dict
    baseline_threshold: dict
    hybrid: dict
    final_retrieval: dict
    final_mode: str
    profile_baseline: dict
    profile_final: dict
    gold_profile: dict
    judge: object
    llm: object
    elapsed_sec: float
    # Профили эксперимента с лимитом длины ответа: {"limit", "final", "gold_context"}.
    max_tokens_experiment: dict = field(default_factory=dict)


def _rows_correctness(rows: list[dict]) -> list[float]:
    return [float(row["correctness"]) for row in rows]


def _rows_recall(rows: list[dict]) -> list[float]:
    """recall@5 только по запросам с ответом в базе: gap-запросы в retrieval-метрики не входят."""
    return [float(row["recall@5"]) for row in rows if row.get("n_relevant", 1) > 0]


def _data_section(corpus) -> dict:
    """Раздел отчёта по этапу 1: аудит «до/после», отброшенные разделы, примеры, alias-группы."""
    return {
        "dataset": str(config.DATASET_PATH),
        "before": corpus.audit_before,
        "after": corpus.audit_after,
        "dropped": corpus.dropped,
        "examples": corpus.examples,
        "alias_groups": data.alias_groups_summary(corpus.docs),
        "n_queries": len(corpus.queries),
        "query_kinds": _count_kinds(corpus.queries),
    }


def _storage_section(experiment) -> dict:
    """Раздел про хранилище: бэкенд, тип индекса и число векторов."""
    return {
        "backend": experiment.index.backend,
        "index_type": "IndexFlatIP",
        "n_vectors": len(experiment.chunks),
    }


def _make_embedder():
    from .embeddings import E5Embedder

    return E5Embedder(model_name=config.EMBED_MODEL)


def _make_reranker():
    if not config.RERANK_ENABLED:
        return None
    from .retrieval import CrossEncoderReranker

    return CrossEncoderReranker(model_name=config.RERANK_MODEL)


def run_all(strategy: str = "sentence", use_llm: bool = True, write: bool = True, use_reranker: bool | None = None) -> RunResult:
    """Выполнить полный цикл: корпус -> чанкинг -> поиск -> улучшение -> генерация -> оценка.

    Порядок этапов повторяет задание: нельзя улучшать поиск, не измерив
    baseline, и нельзя оценивать генерацию, не зафиксировав итоговый режим
    поиска. Все кандидаты улучшения меряются на одном наборе запросов и одних
    метриках — иначе сравнение нечестное. Baseline фиксируется при threshold=0,
    чтобы отделить эффект самого поиска от эффекта порога.
    """
    started = time.perf_counter()
    config.ensure_dirs()
    report: dict = {}

    # --- Этап 1. Корпус -----------------------------------------------------
    corpus = pipeline.prepare_corpus()
    report["data"] = _data_section(corpus)

    # --- Этап 2. Чанкинг и эмбеддинги --------------------------------------
    embedder = _make_embedder()
    experiments = {name: pipeline.build_experiment(corpus, name, embedder) for name in ("fixed", "sentence")}
    comparison = pipeline.compare_chunking(corpus, experiments, embedder)
    comparison["ablation"] = _chunking_ablation(corpus, embedder)
    report["chunking"] = comparison

    chosen = experiments[strategy]
    base_retriever = pipeline.make_retriever(chosen, embedder)

    # --- Этап 3. Retrieval --------------------------------------------------
    calibration = pipeline.calibrate(corpus, base_retriever)
    threshold = float(calibration["choice"]["threshold"])
    baseline = evaluation.evaluate_retrieval(base_retriever, corpus.queries, corpus.aliases, mode="dense", threshold=0.0)
    baseline_threshold = evaluation.evaluate_retrieval(
        base_retriever, corpus.queries, corpus.aliases, mode="dense", threshold=threshold
    )
    report["retrieval"] = {
        "storage": _storage_section(chosen),
        "calibration": calibration,
        "metadata_filter_demo": pipeline.metadata_filter_demo(base_retriever, "сколько стоит подписка и как её отменить"),
        "baseline": _strip_rows(baseline),
        "baseline_with_threshold": _strip_rows(baseline_threshold),
    }

    # --- Этап 4. Улучшение --------------------------------------------------
    hybrid = evaluation.evaluate_retrieval(base_retriever, corpus.queries, corpus.aliases, mode="hybrid", threshold=threshold)
    reranker = _make_reranker() if (use_reranker is None or use_reranker) else None
    if reranker is not None:
        rerank_retriever = pipeline.make_retriever(chosen, embedder, reranker=reranker, threshold=threshold)
        reranked = evaluation.evaluate_retrieval(rerank_retriever, corpus.queries, corpus.aliases, mode="dense+rerank", threshold=threshold)
    else:
        rerank_retriever = None
        reranked = None

    # Кандидаты улучшения из урока: порог, гибрид BM25+RRF, реранкер.
    # Выбираем по recall@5 на одном и том же наборе; цену (задержку) считаем
    # отдельно, чтобы «лучше» не означало «любой ценой».
    candidates = {"dense": baseline_threshold, "hybrid": hybrid}
    if reranked is not None:
        candidates["dense+rerank"] = reranked
    final_mode = max(candidates, key=lambda name: candidates[name]["overall"]["recall@5"])
    final_retrieval = candidates[final_mode]
    if final_mode == "dense+rerank" and rerank_retriever is not None:
        retriever = rerank_retriever
    else:
        retriever = base_retriever

    report["improvement"] = {
        "candidates": {name: _strip_rows(metrics) for name, metrics in candidates.items()},
        "chosen": final_mode,
        "bootstrap_recall": evaluation.bootstrap_ci(_rows_recall(baseline["rows"]), _rows_recall(final_retrieval["rows"])),
        "latency_ms": {
            "dense": _retrieval_latency(base_retriever, corpus.queries, "dense", threshold),
            "hybrid": _retrieval_latency(base_retriever, corpus.queries, "hybrid", threshold),
        },
    }
    if rerank_retriever is not None:
        report["improvement"]["latency_ms"]["dense+rerank"] = _retrieval_latency(
            rerank_retriever, corpus.queries[:10], "dense+rerank", threshold
        )

    # --- Этап 5. Генерация --------------------------------------------------
    llm = get_llm() if use_llm else None
    if llm is None:
        raise RuntimeError("Клиент LLM не сконфигурирован")
    baseline_answers = pipeline.run_answers(base_retriever, corpus.queries, llm, mode="dense", threshold=0.0)
    final_answers = pipeline.run_answers(retriever, corpus.queries, llm, mode=final_mode, threshold=threshold)
    report["generation"] = {
        "llm": {"mode": llm.mode, "name": llm.name, "temperature": config.LLM_TEMPERATURE},
        "system_prompt": SYSTEM_PROMPT,
        "samples": _answer_samples(final_answers, corpus.queries),
    }

    # --- Этап 6. Оценка -----------------------------------------------------
    judge = get_judge(llm)
    profile_baseline = evaluation.evaluate_answers(baseline_answers, corpus.queries, judge, baseline["rows"])
    profile_final = evaluation.evaluate_answers(final_answers, corpus.queries, judge, final_retrieval["rows"])
    gold_answers = pipeline.run_gold_answers(corpus, corpus.queries, llm)
    gold_profile = evaluation.evaluate_answers(gold_answers, corpus.queries, judge)
    for row in profile_final["rows"]:
        row["diagnosis"] = evaluation.diagnose(row)
    max_tokens_experiment = _max_tokens_experiment(
        retriever, corpus, llm, judge, final_mode, threshold, final_retrieval["rows"]
    )

    report["evaluation"] = {
        "judge": {"mode": judge.mode, "name": judge.name},
        "baseline": {k: v for k, v in profile_baseline.items() if k != "rows"},
        "final": {k: v for k, v in profile_final.items() if k != "rows"},
        "gold_context": {k: v for k, v in gold_profile.items() if k != "rows"},
        "correctness_bootstrap": evaluation.bootstrap_ci(
            _rows_correctness(profile_baseline["rows"]), _rows_correctness(profile_final["rows"])
        ),
        "swaps": evaluation.swap_counts(_rows_correctness(profile_baseline["rows"]), _rows_correctness(profile_final["rows"])),
        "worst": evaluation.worst_queries(profile_final["rows"], n=8),
        "diagnosis_counts": _diagnosis_counts(profile_final["rows"]),
        "max_tokens_experiment": _max_tokens_summary(max_tokens_experiment, profile_final, gold_profile),
    }
    report["verdict"] = _verdict(report)
    elapsed = round(time.perf_counter() - started, 2)
    report["run"] = {
        "config": config.RunConfig(
            chunk_strategy=strategy,
            threshold=threshold,
            retrieval_mode=final_mode,
            llm_mode=llm.mode,
            llm_model=llm.name,
        ).as_dict(),
        "environment": pipeline.environment_info(),
        "elapsed_sec": elapsed,
        "n_chunks": len(chosen.chunks),
        "n_docs": len(corpus.alive),
        "index_backend": chosen.index.backend,
    }

    if write:
        _write_artifacts(report, profile_final, final_retrieval["rows"], max_tokens_experiment)

    return RunResult(
        report=report,
        corpus=corpus,
        experiments=experiments,
        chosen=chosen,
        retriever=retriever,
        threshold=threshold,
        comparison=comparison,
        calibration=calibration,
        baseline=baseline,
        baseline_threshold=baseline_threshold,
        hybrid=hybrid,
        final_retrieval=final_retrieval,
        final_mode=final_mode,
        profile_baseline=profile_baseline,
        profile_final=profile_final,
        gold_profile=gold_profile,
        judge=judge,
        llm=llm,
        elapsed_sec=elapsed,
        max_tokens_experiment=max_tokens_experiment,
    )


# --- Вспомогательные функции --------------------------------------------------


def _chunking_ablation(corpus, embedder, configs=((512, 50), (384, 48), (256, 32))) -> list[dict]:
    """Проверить чувствительность к размеру чанка: две стратегии × три размера.

    На корпусе коротких статей 512 токенов означают «раздел = чанк», и стратегии
    неразличимы. Аблация показывает, что происходит, когда документ всё-таки
    приходится резать, — это и есть аргумент за sentence-based.
    """
    from .chunking import build_chunks, chunking_report
    from .embeddings import embed_passages_cached
    from .index import VectorIndex
    from .retrieval import Retriever

    rows = []
    for strategy in ("fixed", "sentence"):
        for size, overlap in configs:
            chunks = build_chunks(corpus.docs, strategy=strategy, size=size, overlap=overlap)
            vectors = embed_passages_cached(embedder, [chunk.text for chunk in chunks])
            retriever = Retriever(VectorIndex(chunks, vectors), embedder=embedder)
            metrics = evaluation.evaluate_retrieval(retriever, corpus.queries, corpus.aliases, mode="dense")
            stats = chunking_report(chunks, strategy)
            rows.append(
                {
                    "strategy": strategy,
                    "size": size,
                    "overlap": overlap,
                    "n_chunks": len(chunks),
                    "chunks_truncated": stats["chunks_truncated"],
                    "truncated_share_pct": stats["truncated_share_pct"],
                    "multi_chunk_docs": stats["multi_chunk_docs"],
                    "recall@5": metrics["overall"]["recall@5"],
                    "mrr": metrics["overall"]["mrr"],
                }
            )
    return rows


def _count_kinds(queries: list[dict]) -> dict:
    return dict(Counter(query["kind"] for query in queries))


def _strip_rows(metrics: dict) -> dict:
    return {key: value for key, value in metrics.items() if key != "rows"}


def _retrieval_latency(retriever, queries: list[dict], mode: str, threshold: float) -> float:
    """Средняя задержка поиска в миллисекундах по первым 20 запросам из ``queries``."""
    times = []
    for query in queries[:20]:
        started = time.perf_counter()
        retriever.retrieve(query["query"], k=config.TOP_K, mode=mode, threshold=threshold)
        times.append(time.perf_counter() - started)
    return round(1000 * float(np.mean(times)), 2) if times else 0.0


def _answer_samples(answers: list[generation.Answer], queries: list[dict], per_kind: int = 1) -> list[dict]:
    samples = []
    seen: dict[str, int] = {}
    for answer, query in zip(answers, queries):
        kind = query["kind"]
        if seen.get(kind, 0) >= per_kind:
            continue
        seen[kind] = seen.get(kind, 0) + 1
        samples.append(
            {
                "kind": kind,
                "query": query["query"],
                "answer": answer.text,
                "refused": answer.refused,
                "refusal_kind": answer.refusal_kind,
                "truncated": answer.truncated,
                "context_titles": [hit.chunk.title for hit in answer.hits],
            }
        )
    return samples


def _diagnosis_counts(rows: list[dict]) -> dict:
    """Сколько раз встретился каждый диагноз; самые частые — первыми."""
    counts = Counter(row["diagnosis"] for row in rows)
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def _max_tokens_experiment(retriever, corpus, llm, judge, mode: str, threshold: float, retrieval_rows: list[dict]) -> dict:
    """Повторить итоговый прогон и gold context с другим лимитом длины ответа.

    Прогон с золотым контекстом сам по себе не доказывает предел модели: при
    ``max_tokens=200`` часть ответов обрывается на полуслове, и судья считает их
    неполными. Здесь меняется только ``max_tokens`` — поиск, промпт, модель и
    судья те же, — поэтому разница в correctness показывает вклад обрыва.
    """
    limit = config.MAX_TOKENS_EXPERIMENT
    if not limit or limit == config.LLM_MAX_TOKENS:
        return {}
    final_answers = pipeline.run_answers(retriever, corpus.queries, llm, mode=mode, threshold=threshold, max_tokens=limit)
    gold_answers = pipeline.run_gold_answers(corpus, corpus.queries, llm, max_tokens=limit)
    return {
        "limit": limit,
        "final": evaluation.evaluate_answers(final_answers, corpus.queries, judge, retrieval_rows),
        "gold_context": evaluation.evaluate_answers(gold_answers, corpus.queries, judge),
    }


def _length_profile(profile: dict) -> dict:
    """Метрики, которые зависят от длины ответа."""
    overall = profile["overall"]
    keys = ("correctness", "answerable_correctness", "faithfulness", "answer_relevance", "truncated", "proper_refusals", "soft_refusals")
    summary = {key: overall[key] for key in keys}
    summary["avg_answer_chars"] = round(float(np.mean([len(row["answer"]) for row in profile["rows"]])), 1)
    return summary


def _max_tokens_summary(experiment: dict, profile_final: dict, gold_profile: dict) -> dict:
    """Раздел отчёта: базовый лимит против экспериментального на тех же запросах."""
    if not experiment:
        return {"enabled": False}
    base_limit, limit = config.LLM_MAX_TOKENS, experiment["limit"]
    summary: dict = {"enabled": True, "limits": [base_limit, limit]}
    for name, base in (("final", profile_final), ("gold_context", gold_profile)):
        alternative = experiment[name]
        before = _rows_correctness(base["rows"])
        after = _rows_correctness(alternative["rows"])
        # Сколько ошибок исчезло именно у оборванных ответов: прямой вклад лимита.
        fixed_truncated = sum(
            1
            for base_row, row in zip(base["rows"], alternative["rows"])
            if base_row["truncated"] and base_row["correctness"] == 0 and row["correctness"] == 1
        )
        summary[name] = {
            str(base_limit): _length_profile(base),
            str(limit): _length_profile(alternative),
            "bootstrap": evaluation.bootstrap_ci(before, after),
            "swaps": evaluation.swap_counts(before, after),
            "fixed_truncated": fixed_truncated,
        }
    return summary


def _verdict(report: dict) -> dict:
    final = report["evaluation"]["final"]["overall"]
    baseline_recall = report["retrieval"]["baseline"]["overall"]["recall@5"]
    final_recall = max(c["overall"]["recall@5"] for c in report["improvement"]["candidates"].values())
    return {
        "targets": {"recall_at_5": config.RECALL_TARGET, "correctness": config.CORRECTNESS_TARGET},
        "actual": {
            "recall_at_5_baseline": baseline_recall,
            "recall_at_5_final": final_recall,
            "correctness": final["correctness"],
            "proper_refusals": f"{final['proper_refusals']}/{report['data']['query_kinds'].get('gap', 0)}",
        },
        "recall_target_met": final_recall >= config.RECALL_TARGET,
        "correctness_target_met": final["correctness"] >= config.CORRECTNESS_TARGET,
        "llm_dependent": report["generation"]["llm"]["mode"] != "api",
        "note": (
            "Метрики генерации получены в offline-режиме LLM и не являются финальными: "
            "после подключения модели их нужно пересчитать (см. docs/LLM_SETUP.md)."
            if report["generation"]["llm"]["mode"] != "api"
            else "Метрики получены на реальной LLM через OpenAI-совместимый API."
        ),
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    """Записать построчный JSONL (по одному объекту на строку)."""
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_artifacts(report: dict, profile: dict, retrieval_rows: list[dict], max_tokens_experiment: dict | None = None) -> None:
    pipeline.write_json(config.OUTPUTS_DIR / "report.json", report)
    _write_jsonl(config.OUTPUTS_DIR / "answers.jsonl", profile["rows"])
    _write_jsonl(config.OUTPUTS_DIR / "retrieval_rows.jsonl", retrieval_rows)
    if max_tokens_experiment:
        limit = max_tokens_experiment["limit"]
        _write_jsonl(config.OUTPUTS_DIR / f"answers_max_tokens_{limit}.jsonl", max_tokens_experiment["final"]["rows"])

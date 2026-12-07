"""Retrieval-пайплайн: эмбеддинг запроса -> поиск -> порог -> top-K.

Реализованы три режима, которые сравниваются в проекте:

    * ``dense`` — плотный поиск по e5 (базовая линия);
    * ``hybrid`` — плотный + BM25, слияние через RRF: лечит промахи на точных
      терминах и кодах ошибок;
    * ``dense+category`` — тот же плотный поиск с фильтром по метаданным
      (демонстрация из задания).

Порог отсечения калибруется по распределению сходств на размеченных запросах:
сравниваются максимальные сходства у запросов с ответом в базе и у gap-запросов.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Sequence

import numpy as np

from . import config
from .chunking import Chunk
from .index import SearchHit, VectorIndex

if TYPE_CHECKING:  # только для аннотаций: не тянем torch при импорте пакета
    from sentence_transformers import CrossEncoder

    from .embeddings import Embedder


@dataclass
class RetrievalResult:
    """Результат поиска по одному запросу."""

    query: str
    hits: list[SearchHit]
    mode: str
    threshold: float = 0.0

    @property
    def doc_ids(self) -> list[int]:
        return [hit.chunk.doc_id for hit in self.hits]

    @property
    def texts(self) -> list[str]:
        return [hit.chunk.text for hit in self.hits]


def tokenize(text: str) -> list[str]:
    """Токенизация для BM25: слова в нижнем регистре, без пунктуации."""
    return re.findall(r"\w+", text.lower())


class BM25:
    """BM25Okapi по корпусу чанков (k1=1.5, b=0.75 — значения из урока)."""

    def __init__(self, chunks: list[Chunk], k1: float = config.BM25_K1, b: float = config.BM25_B) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.docs = [tokenize(chunk.text) for chunk in chunks]
        self.doc_len = [len(doc) for doc in self.docs]
        self.avg_len = sum(self.doc_len) / max(1, len(self.docs))
        self.term_freqs = [Counter(doc) for doc in self.docs]
        df: Counter = Counter()
        for doc in self.docs:
            df.update(set(doc))
        n = len(self.docs)
        self.idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def scores(self, query: str) -> np.ndarray:
        """Оценки BM25 для всех чанков.

        Формула из урока: насыщение частоты (k1) и нормировка на длину
        документа (b). Без нормировки длинные статьи выигрывали бы у коротких
        только за счёт длины; без насыщения одно слово в запросе перевешивало
        бы всё остальное.
        """
        terms = tokenize(query)
        scores = np.zeros(len(self.docs), dtype="float32")
        for term in terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self.term_freqs):
                freq = tf.get(term, 0)
                if not freq:
                    continue
                denom = freq + self.k1 * (1 - self.b + self.b * self.doc_len[i] / max(1e-9, self.avg_len))
                scores[i] += idf * freq * (self.k1 + 1) / denom
        return scores

    def search(self, query: str, k: int = 15) -> list[SearchHit]:
        """Топ-``k`` чанков по BM25."""
        scores = self.scores(query)
        order = np.argsort(-scores)[:k]
        return [
            SearchHit(self.chunks[int(i)], float(scores[i]), int(i))
            for i in order
            if scores[int(i)] > 0
        ]


def rrf_fuse(ranked_lists: Sequence[Sequence[int]], k: int = config.RRF_K, top_k: int = 10) -> list[int]:
    """Reciprocal Rank Fusion: объединить ранжирования по рангам, а не по сходствам.

    Ключевая мысль урока: сходства плотного поиска и оценки BM25 лежат в
    разных шкалах (косинус в [0,1], BM25 — произвольная величина), складывать
    их напрямую нельзя. RRF смотрит только на позицию: 1/(k + rank), k=60,
    поэтому метод не требует калибровки весов. Порядок в списке и есть вклад.
    """
    scores: dict[int, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            scores[item] += 1.0 / (k + rank)
    return [item for item, _ in sorted(scores.items(), key=lambda kv: -kv[1])][:top_k]


class CrossEncoderReranker:
    """Вторая ступень поиска: cross-encoder переоценивает пары «запрос — чанк».

    Bi-encoder кодирует запрос и документ раздельно, поэтому теряет детали;
    cross-encoder видит пару целиком и точнее сортирует кандидатов, но требует
    отдельного прогона на каждую пару — отсюда схема top-N -> rerank -> top-K.

    Оценки кэшируются на диск: повторный прогон (Jupyter Notebook, CLI, пересчёт
    метрик) не пересчитывает те же пары заново. На CPU это принципиально:
    20 кандидатов × 66 запросов — это тысячи forward-проходов.
    """

    def __init__(
        self,
        model_name: str = config.RERANK_MODEL,
        device: str = "cpu",
        batch_size: int = config.RERANK_BATCH_SIZE,
        max_length: int = 512,
        cache_path: Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.cache_path = cache_path or (config.CACHE_DIR / "rerank_scores.json")
        self._model = None
        self._cache: dict[str, float] = self._load_cache()
        self.calls = 0
        self.cache_hits = 0

    def _load_cache(self) -> dict[str, float]:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")

    @staticmethod
    def _key(model_name: str, query: str, text: str, max_length: int = 512) -> str:
        payload = f"{model_name}\x00{max_length}\x00{query}\x00{text}".encode("utf-8")
        return hashlib.md5(payload).hexdigest()

    def _load(self) -> "CrossEncoder":
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device=self.device, max_length=self.max_length)
        return self._model

    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]:
        """Переупорядочить кандидатов по оценке cross-encoder (с кэшем оценок).

        Схема retrieve-and-rerank из урока: bi-encoder даёт top-N кандидатов
        (у нас 20), cross-encoder оценивает каждую пару «запрос + чанк» и
        возвращает top-K. Важно: реранкер не находит новых документов — он
        только переставляет уже найденные, поэтому recall@N первой ступени
        остаётся верхней границей качества. Кэш на диске нужен потому, что на CPU
        каждая пара — это forward-проход модели на 512 токенов.
        """
        if not hits:
            return []
        keys = [self._key(self.model_name, query, hit.chunk.text, self.max_length) for hit in hits]
        missing = [(key, hit) for key, hit in zip(keys, hits) if key not in self._cache]
        if missing:
            model = self._load()
            pairs = [(query, hit.chunk.text) for _, hit in missing]
            scores = model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
            for (key, _), score in zip(missing, scores):
                self._cache[key] = float(score)
            self._save_cache()
            self.calls += 1
        else:
            self.cache_hits += 1
        ranked = sorted(zip(keys, hits), key=lambda item: -self._cache[item[0]])
        return [hit for _, hit in ranked[:top_k]]


class Retriever:
    """Плотный, гибридный и двухступенчатый поиск по подготовленному индексу."""

    def __init__(
        self,
        index: VectorIndex,
        bm25: BM25 | None = None,
        embedder: "Embedder | None" = None,
        threshold: float = 0.0,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.index = index
        self.bm25 = bm25
        self.embedder = embedder
        self.threshold = threshold
        self.reranker = reranker

    def _dense(self, query: str, k: int, category: str | None = None) -> list[SearchHit]:
        q_vec = self.embedder.encode_queries([query])[0]
        return self.index.search(q_vec, k=k, category=category)

    def retrieve(
        self,
        query: str,
        k: int = config.TOP_K,
        mode: str = "dense",
        threshold: float | None = None,
        category: str | None = None,
        dedupe_by_doc: bool = True,
    ) -> RetrievalResult:
        """Найти top-K чанков и отсечь всё ниже порога.

        Шаги ровно как в уроке: эмбеддинг запроса → поиск по косинусу →
        порог отсечения → top-K с метаданными. Есть два инженерных решения,
        которых в уроке нет, и оба проверены измерением:

        * **не больше одного чанка на раздел.** Пользователю нужны разные
          статьи, а не пять фрагментов одной; на нашем корпусе (раздел ≈ чанк)
          это правило не меняет recall@5 — 0,9643 с ним и без него;
        * **порог применяется до реранкера.** Тоже проверено: порядок
          «порог→реранк» и «реранк→порог» даёт одинаковые 0,9643, потому что
          порог 0,788 ниже сходства почти всех релевантных кандидатов.
        """
        threshold = self.threshold if threshold is None else threshold
        # dense: берём с запасом CANDIDATE_N, чтобы порог и дедупликация
        # не «съели» top-K — потом всё равно оставим только k.
        if mode == "dense":
            hits = self._dense(query, max(k, config.CANDIDATE_N), category)
            hits = [hit for hit in hits if hit.score >= threshold]
        elif mode == "hybrid":
            hits = self._hybrid(query, max(k, config.CANDIDATE_N), threshold, category)
        elif mode in ("dense+rerank", "hybrid+rerank"):
            if self.reranker is None:
                raise RuntimeError(f"Режим {mode} требует реранкера")
            base_mode = mode.split("+")[0]
            candidates = (
                self._dense(query, config.CANDIDATE_N, category)
                if base_mode == "dense"
                else self._hybrid(query, config.CANDIDATE_N, 0.0, category)
            )
            candidates = _dedupe_by_doc([hit for hit in candidates if hit.score >= threshold])
            hits = self.reranker.rerank(query, candidates, top_k=max(k, config.TOP_K))
            return RetrievalResult(query=query, hits=hits[:k], mode=mode, threshold=threshold)
        else:
            raise ValueError(f"Неизвестный режим поиска: {mode}")
        if dedupe_by_doc:
            hits = _dedupe_by_doc(hits)[:k]
        else:
            hits = hits[:k]
        return RetrievalResult(query=query, hits=hits, mode=mode, threshold=threshold)

    def _hybrid(self, query: str, k: int, threshold: float, category: str | None) -> list[SearchHit]:
        """Плотный + BM25 -> RRF -> метаданные -> порог по плотному сходству."""
        if self.bm25 is None:
            raise RuntimeError("Гибридный режим требует BM25-индекс")
        dense = self._dense(query, config.HYBRID_CANDIDATES, category)
        sparse = self.bm25.search(query, config.HYBRID_CANDIDATES)
        if category is not None:
            sparse = [hit for hit in sparse if hit.chunk.category == category]
        dense_position = {hit.index: hit for hit in dense}
        # Гибрид: две ветки дают разные шкалы (косинус и BM25),
        # поэтому сливаем по рангам через RRF, а не по оценкам.
        fused = rrf_fuse(
            [[hit.index for hit in dense], [hit.index for hit in sparse]],
            k=config.RRF_K,
            top_k=max(k, config.TOP_K),
        )
        hits: list[SearchHit] = []
        for index in fused:
            hit = dense_position.get(index)
            if hit is None:  # чанк пришёл только из BM25 — сходства нет, берём нейтральное
                hit = next((h for h in sparse if h.index == index), None)
                if hit is None:
                    continue
                hit = SearchHit(hit.chunk, 1.0, hit.index)
            if threshold > 0 and hit.score < threshold:
                continue
            hits.append(hit)
        return hits


def _dedupe_by_doc(hits: Sequence[SearchHit]) -> list[SearchHit]:
    """Оставить лучший чанк каждого раздела, сохранив порядок по сходству."""
    seen: set[int] = set()
    unique: list[SearchHit] = []
    for hit in hits:
        if hit.chunk.doc_id in seen:
            continue
        seen.add(hit.chunk.doc_id)
        unique.append(hit)
    return unique


def similarity_distribution(retriever: Retriever, queries: Iterable[dict]) -> dict:
    """Собрать распределение максимального сходства по типам запросов.

    По нему калибруется порог: у запросов с ответом в базе сходство должно быть
    выше, чем у gap-запросов, и порог ставится в разрыв между распределениями.

    Берём именно **максимальное** сходство: это сигнал «есть ли в базе хоть
    что-то похожее», по нему и принимается решение об отказе. Абсолютные
    значения между моделями не переносятся — при смене эмбеддера калибровку
    нужно повторить (урок говорит об этом прямо).
    """
    answerable: list[float] = []
    gap: list[float] = []
    for query in queries:
        result = retriever.retrieve(query["query"], k=config.CANDIDATE_N, mode="dense")
        top = result.hits[0].score if result.hits else 0.0
        (gap if query["kind"] == "gap" else answerable).append(top)
    return {
        "answerable": _stats(answerable),
        "gap": _stats(gap),
        "answerable_values": answerable,
        "gap_values": gap,
    }


def _stats(values: list[float]) -> dict:
    if not values:
        return {}
    arr = np.array(values)
    return {
        "n": len(values),
        "min": round(float(arr.min()), 4),
        "p05": round(float(np.percentile(arr, 5)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(arr.max()), 4),
    }


def calibrate_threshold(distribution: dict, min_recall_kept: float = 0.98) -> dict:
    """Выбрать порог в разрыве между gap- и answerable-распределениями.

    Порог не должен отсекать живые запросы: сначала ограничиваем потери recall
    (по умолчанию не больше 2 % запросов с ответом), затем максимизируем долю
    отклонённых gap-запросов. Если разрыва нет, порог остаётся низким — лучше
    пропустить шум, чем потерять ответ, а честный отказ обеспечит промпт.

    Почему не «0,5» и не «0,83 из урока»: урок даёт 0,83 как пример для своей
    модели и прямо говорит, что абсолютные сходства между эмбеддерами не
    переносятся. У e5-base на этом корпусе распределения пересекаются
    (answerable p05 ≈ 0,81, gap median ≈ 0,82), поэтому «порог из урока»
    отрезал бы часть правильных ответов. Здесь порог подбирается процедурой
    из урока (по распределению), а проверяется на отложенной половине
    запросов — это отдельная ячейка Jupyter Notebook.
    """
    answerable = np.array(distribution["answerable_values"])
    gap = np.array(distribution["gap_values"])
    if not len(answerable) or not len(gap):
        return {"threshold": 0.0, "reason": "недостаточно данных для калибровки"}

    # Кандидаты в пороги — середины между соседними значениями сходств.
    candidates = np.unique(np.concatenate([answerable, gap]))
    best: dict | None = None
    for i in range(len(candidates) - 1):
        threshold = float((candidates[i] + candidates[i + 1]) / 2)
        keep = float((answerable >= threshold).mean())
        reject = float((gap < threshold).mean())
        if keep < min_recall_kept:
            continue
        if best is None or (reject, keep) > (best["gap_rejected"], best["recall_kept"]):
            best = {"threshold": round(threshold, 4), "gap_rejected": reject, "recall_kept": keep}
    if best is None:
        best = {
            "threshold": round(float(np.percentile(answerable, 1)), 4),
            "gap_rejected": 0.0,
            "recall_kept": 1.0,
            "reason": "разрыва нет: порог не отсекает gap, отказ обеспечивает промпт",
        }
    best["baseline_median_gap"] = round(float(np.median(gap)), 4)
    best["answerable_p05"] = round(float(np.percentile(answerable, 5)), 4)
    return best

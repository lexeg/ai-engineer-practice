"""Векторный индекс поверх FAISS.

После очистки в корпусе 150 разделов, при чанках по 512 токенов это 150
чанков. На таком объёме точный перебор (``IndexFlatIP``) — правильный выбор:
recall индекса равен 1, а IVF/HNSW выиграли бы доли миллисекунды. Решение стоит
пересмотреть на десятках тысяч векторов (урок «FAISS: индексы, скорость и
компромиссы»).

Если ``faiss`` не установлен, поиск идёт через numpy: результат тот же,
медленнее только на больших объёмах.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .chunking import Chunk


@dataclass
class SearchHit:
    """Один результат поиска: чанк, его позиция и сходство."""

    chunk: Chunk
    score: float
    index: int


class VectorIndex:
    """Точный индекс косинусного поиска (inner product по L2-нормированным векторам).

    Почему без IVF/HNSW — см. docstring модуля.
    """

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Число чанков и векторов не совпадает")
        self.chunks = chunks
        self.vectors = np.ascontiguousarray(vectors, dtype="float32")
        self._index = None
        self._faiss_available = False
        self._build()

    def _build(self) -> None:
        try:
            import faiss

            # IndexFlatIP = inner product по нормированным векторам = косинус.
            index = faiss.IndexFlatIP(self.vectors.shape[1])
            index.add(self.vectors)
            self._index = index
            self._faiss_available = True
        except Exception:  # faiss не установлен — ищем через numpy, результат тот же
            self._index = None
            self._faiss_available = False

    @property
    def backend(self) -> str:
        return "faiss.IndexFlatIP" if self._faiss_available else "numpy-exact"

    def search(
        self,
        query_vector: np.ndarray,
        k: int = 5,
        category: str | None = None,
        allowed_doc_ids: set[int] | None = None,
    ) -> list[SearchHit]:
        """Топ-``k`` чанков по косинусу с фильтрами по метаданным."""
        q = np.ascontiguousarray(query_vector.reshape(1, -1), dtype="float32")
        if category is not None or allowed_doc_ids is not None:
            return self._filtered_search(q, k, category, allowed_doc_ids)

        k = min(k, len(self.chunks))
        if self._faiss_available:
            scores, indices = self._index.search(q, k)
            return [
                SearchHit(self.chunks[int(idx)], float(score), int(idx))
                for score, idx in zip(scores[0], indices[0])
                if idx >= 0
            ]
        scores = (self.vectors @ q[0]).astype("float32")
        order = np.argsort(-scores)[:k]
        return [SearchHit(self.chunks[int(i)], float(scores[i]), int(i)) for i in order]

    def _filtered_search(
        self,
        q: np.ndarray,
        k: int,
        category: str | None,
        allowed_doc_ids: set[int] | None,
    ) -> list[SearchHit]:
        """Фильтр по метаданным с гарантией полного top-K.

        Если отфильтровать уже готовый top-K, внутри нужной категории может
        остаться меньше K чанков (урок об этом предупреждает). Поэтому здесь
        фильтр работает до отбора: считаем сходство со всеми векторами,
        сортируем и набираем K чанков нужной категории. Для точного индекса
        это дёшево; в ANN-индексе понадобился бы встроенный фильтр (payload
        index в Qdrant, ``where`` в Chroma).
        """
        scores = (self.vectors @ q[0]).astype("float32")
        order = np.argsort(-scores)
        hits: list[SearchHit] = []
        for i in order:
            chunk = self.chunks[int(i)]
            if category is not None and chunk.category != category:
                continue
            if allowed_doc_ids is not None and chunk.doc_id not in allowed_doc_ids:
                continue
            hits.append(SearchHit(chunk, float(scores[i]), int(i)))
            if len(hits) >= k:
                break
        return hits

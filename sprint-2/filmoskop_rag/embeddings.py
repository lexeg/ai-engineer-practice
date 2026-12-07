"""Эмбеддинги чанков и запросов.

Модель по умолчанию — ``intfloat/multilingual-e5-small``: та же линейка e5, что
и в теории курса (``multilingual-e5-base``), но меньше и помещается в память
CPU. Обязательные префиксы ``passage:``/``query:`` и L2-нормализация взяты из
уроков: только с ними inner product равен косинусному сходству.

Векторы кэшируются в ``outputs/cache`` по хэшу текстов и имени модели, чтобы
повторные прогоны Jupyter Notebook не считали одно и то же заново.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from . import config


class Embedder(Protocol):
    """Минимальный контракт эмбеддера, нужный пайплайну."""

    name: str
    dim: int

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...


class E5Embedder:
    """Обёртка над sentence-transformers с префиксами e5 и нормализацией.

    Три требования урока «Эмбеддинги» соблюдаются буквально:
    1) модель e5 обучена с префиксами — без ``passage:``/``query:`` качество
       заметно падает, поэтому префикс обязателен и разный для документа и
       запроса;
    2) ``normalize_embeddings=True`` — векторы приводятся к единичной длине;
    3) после нормализации скалярное произведение равно косинусу, поэтому в
       FAISS используется ``IndexFlatIP`` (inner product), а не L2.
    """

    def __init__(self, model_name: str = config.EMBED_MODEL, device: str = config.EMBED_DEVICE) -> None:
        self.name = model_name
        self._device = device
        self._model = None
        self._dim: int | None = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            device = None if self._device in ("", "auto") else self._device
            self._model = SentenceTransformer(self.name, device=device)
            self._dim = int(self._model.get_sentence_embedding_dimension())
        return self._model

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._load()
        return int(self._dim or 0)

    def _encode(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        model = self._load()
        prepared = [f"{prefix}{text}" for text in texts]
        vectors = model.encode(
            prepared,
            normalize_embeddings=True,
            batch_size=config.EMBED_BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        # FAISS требует непрерывный float32 — иначе падает на add().
        return np.ascontiguousarray(vectors, dtype="float32")

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        """Кодировать документы: префикс `passage:` — как в уроке."""
        return self._encode(texts, "passage: ")

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        """Кодировать запросы: префикс `query:` — другим префиксом нельзя."""
        return self._encode(texts, "query: ")


class HashingEmbedder:
    """Детерминированный офлайн-эмбеддер для тестов: хэширование слов и биграмм.

    Семантику не моделирует и для итоговых метрик не используется — нужен,
    чтобы unit-тесты не зависели от скачанных моделей.
    """

    name = "hashing-baseline"
    dim = 256

    @staticmethod
    def _tokens(text: str) -> list[str]:
        cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
        words = cleaned.split()
        return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for token in self._tokens(text):
                digest = hashlib.md5(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 else -1.0
                matrix[row, index] += sign
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return np.ascontiguousarray(matrix / norms, dtype="float32")

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts)


def _cache_key(texts: Sequence[str], model_name: str) -> str:
    digest = hashlib.sha1(model_name.encode("utf-8"))
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()[:16]


def embed_passages_cached(
    embedder: Embedder,
    texts: Sequence[str],
    cache_dir: Path = config.CACHE_DIR,
    use_cache: bool = True,
) -> np.ndarray:
    """Посчитать (или поднять из кэша) векторы чанков."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(texts, embedder.name)
    cache_path = cache_dir / f"passages-{key}-{embedder.dim}.npy"
    meta_path = cache_dir / f"passages-{key}-{embedder.dim}.json"
    if use_cache and cache_path.exists():
        return np.load(cache_path)
    vectors = embedder.encode_passages(texts)
    np.save(cache_path, vectors)
    meta_path.write_text(
        json.dumps({"model": embedder.name, "n": len(texts), "dim": int(vectors.shape[1])}, ensure_ascii=False),
        encoding="utf-8",
    )
    return vectors

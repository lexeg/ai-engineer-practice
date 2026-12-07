"""Токенизация для чанкинга: считаем токены тем же токенайзером, что и эмбеддер.

В теории курса размер чанка измеряется в токенах (``tiktoken``/``cl100k_base``).
Здесь используется токенайзер модели эмбеддингов: его окно — реальное
ограничение на длину чанка, и считать «токены модели» честнее, чем токены
чужого словаря.
"""

from __future__ import annotations

from functools import lru_cache

from . import config


@lru_cache(maxsize=4)
def get_tokenizer(model_name: str = config.EMBED_MODEL):
    """Вернуть HuggingFace-токенайзер модели эмбеддингов (кэшируется)."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def encode(text: str, model_name: str = config.EMBED_MODEL) -> list[int]:
    """Токенизировать текст."""
    return get_tokenizer(model_name).encode(text, add_special_tokens=False)


def decode(tokens: list[int], model_name: str = config.EMBED_MODEL) -> str:
    """Декодировать токены обратно в текст."""
    return get_tokenizer(model_name).decode(tokens, skip_special_tokens=True)


def count_tokens(text: str, model_name: str = config.EMBED_MODEL) -> int:
    """Посчитать число токенов в тексте."""
    if not text:
        return 0
    return len(encode(text, model_name))

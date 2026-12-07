"""Две стратегии чанкинга из урока «Чанкинг: как разбить документ для поиска».

Сравниваем:
    * ``fixed`` — жёсткие окна по 512 токенов с перекрытием 50 (как
      ``TokenChunker`` из теории);
    * ``sentence`` — нарезка по границам предложений, пачки до 512 токенов с
      перекрытием в одно предложение (как ``SentenceChunker``).

Обе стратегии получают одинаковый префикс заголовка раздела: так заголовок
попадает в вектор, и чанк, вырванный из середины статьи, не теряет тему.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import config
from .data import Document
from .tokenization import count_tokens, decode, encode

ABBREVIATIONS = {
    "т",
    "е",
    "д",
    "п",
    "др",
    "г",
    "гг",
    "руб",
    "стр",
    "рис",
    "см",
    "напр",
    "им",
    "ул",
    "т.е",
    "т.д",
}
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")


@dataclass
class Chunk:
    """Единица поиска: фрагмент раздела с метаданными."""

    chunk_id: str
    doc_id: int
    title: str
    category: str
    text: str
    n_tokens: int
    strategy: str
    position: int
    alias_group: int

    @property
    def search_text(self) -> str:
        """Текст, который уходит в эмбеддер (заголовок уже внутри ``text``)."""
        return self.text


def split_sentences(text: str) -> list[str]:
    """Разбить текст на предложения, не разрывая аббревиатуры и инициалы."""
    raw_parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(text) if p.strip()]
    sentences: list[str] = []
    for part in raw_parts:
        if sentences:
            prev_word = re.split(r"[\s(]", sentences[-1])[-1].strip(".,;:!?«»\"").lower()
            if prev_word in ABBREVIATIONS or len(prev_word) == 1:
                sentences[-1] = f"{sentences[-1]} {part}"
                continue
        sentences.append(part)
    return sentences


def fixed_size_chunks(text: str, size: int, overlap: int) -> list[str]:
    """Жёсткие окна по ``size`` токенов с перекрытием ``overlap``."""
    tokens = encode(text)
    if len(tokens) <= size:
        return [text.strip()]
    chunks: list[str] = []
    start = 0
    step = max(1, size - overlap)
    while start < len(tokens):
        chunks.append(decode(tokens[start : start + size]).strip())
        if start + size >= len(tokens):
            break
        start += step
    return [c for c in chunks if c]


def sentence_chunks(text: str, max_tokens: int, overlap_sentences: int = 1) -> list[str]:
    """Пачки целых предложений не длиннее ``max_tokens``.

    Перекрытие — последние ``overlap_sentences`` предложений предыдущего чанка:
    факт, разрезанный между чанками, остаётся хотя бы в одном целиком.

    Это реализация sentence-based стратегии из урока: режем только по границам
    предложений (в уроке для этого берут razdel), поэтому подлежащее и сказуемое
    не оказываются в разных чанках. Перекрытие в 1 предложение — практический
    аналог «10–20 % токенов»: на чанке ~500 токенов предложение как раз даёт
    несколько процентов страховки на стыке.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []
    chunks: list[str] = []
    buffer: list[str] = []
    buffer_tokens = 0
    for sentence in sentences:
        sentence_tokens = count_tokens(sentence)
        if sentence_tokens > max_tokens:
            # Предложение длиннее окна — режем принудительно, иначе чанк не влезет.
            if buffer:
                chunks.append(" ".join(buffer))
                buffer, buffer_tokens = [], 0
            chunks.extend(fixed_size_chunks(sentence, max_tokens, max_tokens // 10))
            continue
        if buffer and buffer_tokens + sentence_tokens > max_tokens:
            chunks.append(" ".join(buffer))
            keep = buffer[-overlap_sentences:] if overlap_sentences else []
            buffer = list(keep)
            buffer_tokens = count_tokens(" ".join(buffer)) if buffer else 0
        buffer.append(sentence)
        buffer_tokens += sentence_tokens
    if buffer:
        chunks.append(" ".join(buffer))
    return [c for c in chunks if c.strip()]


def _body_with_title(doc: Document) -> str:
    """Текст раздела с заголовком внутри, без дублирующейся первой строки.

    В HTML-выгрузке первая строка часто дублирует заголовок с хвостом
    «— Справка «Фильмоскопа»». Убираем её, чтобы заголовок не повторялся
    в чанке дважды (лишний шум и в эмбеддинге, и в промпте). Заголовок —
    часть смысла: чанк из середины статьи без него теряет тему.
    """
    body = doc.text.strip()
    header = doc.title.strip()
    first_line, _, rest = body.partition("\n")
    if header and header.lower() in first_line.lower() and rest.strip():
        body = rest.strip()
    if header and not body.lower().startswith(header.lower()):
        body = f"{header}. {body}"
    return body


def _split_body(body: str, strategy: str, size: int, overlap: int) -> list[str]:
    """Нарезать тело раздела выбранной стратегией."""
    if strategy == "fixed":
        return fixed_size_chunks(body, size, overlap)
    if strategy == "sentence":
        # Шаг перекрытия задан в токенах (50), но sentence-based меряет
        # перекрытие предложениями: 50 токенов ≈ одно предложение.
        return sentence_chunks(body, size, overlap_sentences=max(1, overlap // 50))
    raise ValueError(f"Неизвестная стратегия чанкинга: {strategy}")


def chunk_document(doc: Document, strategy: str, size: int, overlap: int) -> list[Chunk]:
    """Нарезать один раздел выбранной стратегией, добавив заголовок в начало.

    Обе стратегии получают одинаковый префикс заголовка — иначе сравнение
    стратегий было бы нечестным (контекстуализация чанка из урока).
    """
    body = _body_with_title(doc)
    pieces = _split_body(body, strategy, size, overlap)
    return [
        Chunk(
            chunk_id=f"{doc.doc_id}:{index}",
            doc_id=doc.doc_id,
            title=doc.title,
            category=doc.category,
            text=piece,
            n_tokens=count_tokens(piece),
            strategy=strategy,
            position=index,
            alias_group=doc.alias_group if doc.alias_group is not None else doc.doc_id,
        )
        for index, piece in enumerate(pieces)
        if piece.strip()
    ]


def build_chunks(docs: list[Document], strategy: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[Chunk]:
    """Нарезать корпус: по одному представителю каждой alias-группы."""
    chunks: list[Chunk] = []
    seen_groups: set[int] = set()
    for doc in docs:
        if doc.flags.get("dropped"):
            continue
        group = doc.alias_group if doc.alias_group is not None else doc.doc_id
        if group in seen_groups:
            continue
        seen_groups.add(group)
        chunks.extend(chunk_document(doc, strategy, size, overlap))
    return chunks


def is_truncated(chunk: str) -> bool:
    """Эвристика урока: чанк оборван, если не кончается знаком конца предложения."""
    return not chunk.rstrip().endswith((".", "!", "?", "…", "»", '"'))


def chunking_report(chunks: list[Chunk], strategy: str) -> dict:
    """Сводка качества нарезки: распределение размеров и целостность.

    Ровно те признаки, которые урок советует смотреть перед выбором стратегии:
    min/p50/p90/max, доля чанков короче MIN_CHUNK_TOKENS, доля оборванных и
    число документов, распавшихся на несколько чанков. Метрики поиска сами по
    себе не показывают, что нарезка рвёт факты, — эти числа показывают.
    """
    sizes = sorted(c.n_tokens for c in chunks)
    n = len(sizes)
    short = sum(1 for s in sizes if s < config.MIN_CHUNK_TOKENS)
    truncated = sum(1 for c in chunks if is_truncated(c.text))
    per_doc: dict[int, int] = {}
    for chunk in chunks:
        per_doc[chunk.doc_id] = per_doc.get(chunk.doc_id, 0) + 1
    return {
        "strategy": strategy,
        "n_chunks": n,
        "n_docs": len(per_doc),
        "tokens_min": sizes[0] if sizes else 0,
        "tokens_p50": sizes[n // 2] if sizes else 0,
        "tokens_p90": sizes[int(round(0.9 * (n - 1)))] if sizes else 0,
        "tokens_max": sizes[-1] if sizes else 0,
        "tokens_mean": round(sum(sizes) / n, 1) if sizes else 0.0,
        "chunks_shorter_than_100": short,
        "chunks_truncated": truncated,
        "truncated_share_pct": round(100 * truncated / n, 1) if n else 0.0,
        "chunks_per_doc_mean": round(n / len(per_doc), 2) if per_doc else 0.0,
        "multi_chunk_docs": sum(1 for v in per_doc.values() if v > 1),
    }

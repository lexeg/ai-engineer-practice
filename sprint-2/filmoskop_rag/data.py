"""Загрузка, аудит и очистка корпуса базы знаний «Фильмоскопа».

Модуль повторяет логику урока «Документы на вход: форматы, очистка,
нормализация»: сначала измеряем дефекты эвристиками (доля мусорных символов,
остатки разметки, подозрительные длины, дубли), затем чиним текст и повторно
меряем теми же эвристиками.

Ключевые решения:
    * HTML-разметка снимается вместе с шаблонной разметкой страницы
      (boilerplate): меню, хлебные крошки, cookie-баннер, футер — иначе она
      попадает в чанки и в ответы;
    * некорректная кодировка (mojibake: UTF-8, прочитанный как latin-1 или
      cp1251) восстанавливается посимвольно, чтобы не потерять эмодзи и латиницу;
    * переносы слов дефисом через перевод строки склеиваются: «требуетс-\\nя»
      превращается в «требуется»;
    * внутренние документы, служебные страницы, обрывки без связного текста и
      устаревшие (архивные) статьи выбрасываются;
    * почти-дубли не удаляются, а сводятся в alias-группы: разметка ссылается
      то на одну, то на другую статью пары, и удаление дубля сломало бы recall.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Iterable

from .tokenization import count_tokens

# Теги, содержимое которых не является текстом статьи.
SKIP_TAGS = {
    "script",
    "style",
    "noscript",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "button",
    "svg",
}
# Классы шаблонной разметки страницы в выгрузке HTML.
SKIP_CLASS_MARKERS = (
    "main-menu",
    "breadcrumbs",
    "cookie-banner",
    "kb-related",
    "kb-feedback",
    "footer",
)
BLOCK_TAGS = {"p", "div", "section", "article", "main", "blockquote", "ul", "ol", "table"}
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}

HTML_TAG_RE = re.compile(r"<[a-zA-Z/!][^>]*>")
MOJIBAKE_CHARS = re.compile(r"[ÐÑ]")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\ufeff]")
HYPHEN_BREAK_RE = re.compile(r"(?<=[A-Za-zА-Яа-яЁё])-\s*\n\s*(?=[A-Za-zА-Яа-яЁё])")

# Латинские символы, которые в корпусе встречаются как двойники кириллицы.
# Заменяются только для сравнения дублей, исходный текст не меняется.
CONFUSABLES = str.maketrans(
    {
        "a": "а",
        "b": "в",
        "c": "с",
        "e": "е",
        "h": "н",
        "k": "к",
        "m": "м",
        "o": "о",
        "p": "р",
        "t": "т",
        "x": "х",
        "y": "у",
    }
)


@dataclass
class Document:
    """Раздел базы знаний после очистки."""

    doc_id: int
    title: str
    category: str
    format: str
    raw: str
    text: str
    flags: dict[str, object] = field(default_factory=dict)
    alias_group: int | None = None

    @property
    def is_answerable_source(self) -> bool:
        return not self.flags.get("dropped", False)


# --- Восстановление кодировки -------------------------------------------------


def _demojibake_with(codec: str, text: str) -> str:
    """Развернуть «UTF-8, прочитанный как однобайтовая кодировка», посимвольно.

    Почему не ``text.encode(codec).decode("utf-8")`` одной строкой: в тексте
    есть эмодзи и редкие символы, которых нет в однобайтовой кодировке, и
    строгий ``encode`` падает на всей строке. Здесь кодируем по символу и
    накапливаем байты; символ, которого нет в кодировке, оставляем как есть,
    а накопленные байты перед ним декодируем (неполные последовательности
    отбрасываются).
    """
    out: list[str] = []
    buf = bytearray()
    for ch in text:
        try:
            buf += ch.encode(codec)
        except UnicodeEncodeError:
            if buf:
                out.append(buf.decode("utf-8", errors="ignore"))
                buf.clear()
            out.append(ch)
    if buf:
        out.append(buf.decode("utf-8", errors="ignore"))
    return "".join(out)


def demojibake(text: str) -> str:
    """Восстановить текст, испорченный двойной перекодировкой.

    Урок «Документы на вход» требует «исправлять причину, а не симптом»:
    кодировку не лечим удалением раздела, а восстанавливаем.

    В корпусе встречаются два вида порчи: UTF-8, прочитанный как latin-1
    («ÐžÐ±Ð¾Ð·Ð½Ð°Ñ‡ÐµÐ½Ð¸Ðµ»), и UTF-8, прочитанный как cp1251
    («РћР±РѕР·РЅР°С‡РµРЅРёРµ»). Пробуем оба варианта (плюс cp1252, где байты
    0x80–0x9F отображаются в печатные символы) и выбираем результат, в котором
    больше русских букв и меньше маркеров порчи.
    """
    candidates = [_demojibake_with(codec, text) for codec in ("latin-1", "cp1252", "cp1251")]
    return max(candidates, key=_russian_score)


RU_LETTERS = set("абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
BAD_MARKERS = set("ÐÑЂѓќћџљњѕєіїў‘’“”•ђ")


def _russian_score(candidate: str) -> int:
    """Больше русских букв — лучше; каждый маркер порчи — сильный минус."""
    russian = sum(1 for ch in candidate if ch in RU_LETTERS)
    bad = sum(1 for ch in candidate if ch in BAD_MARKERS or "\x80" <= ch <= "\x9f")
    return russian - 5 * bad


def looks_like_mojibake(text: str) -> bool:
    """Отличить некорректную кодировку от нормального русского текста.

    Признаки: маркеры ``Ð``/``Ñ`` (UTF-8 как latin-1) или аномально высокая
    доля «Р»/«С» среди кириллицы (UTF-8 как cp1251).
    """
    if "Ð" in text or "Ñ" in text:
        return True
    if not MOJIBAKE_CHARS.search(text):
        return False
    letters = [c for c in text if "\u0400" <= c <= "\u04FF"]
    if len(letters) < 20:
        return False
    markers = sum(1 for c in letters if c in "РС")
    return markers / len(letters) > 0.25


# --- HTML-разметка -----------------------------------------------------------


class _ArticleExtractor(HTMLParser):
    """Достать текст статьи из HTML, отбросив навигацию и шаблонную разметку."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0
        self._skip_stack: list[str] = []

    def _is_boilerplate(self, tag: str, attrs: dict[str, str]) -> bool:
        if tag in SKIP_TAGS:
            return True
        classes = (attrs.get("class") or "") + " " + (attrs.get("id") or "")
        return any(marker in classes for marker in SKIP_CLASS_MARKERS)

    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        attrs = dict(attrs_list)
        if self._skip_depth:
            self._skip_stack.append(tag)
            self._skip_depth += 1
            return
        if self._is_boilerplate(tag, attrs):
            self._skip_stack.append(tag)
            self._skip_depth = 1
            return
        if tag == "br":
            self.parts.append("\n")
        elif tag in HEADING_TAGS:
            self.parts.append("\n")
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in ("td", "th"):
            self.parts.append(" | ")
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._skip_depth:
            if self._skip_stack and self._skip_stack[-1] == tag:
                self._skip_stack.pop()
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if tag in BLOCK_TAGS or tag in HEADING_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        self.parts.append(data)

    @property
    def text(self) -> str:
        return "".join(self.parts)


def html_to_text(raw: str) -> str:
    """Снять шаблонную разметку страницы и вернуть чистый текст статьи."""
    parser = _ArticleExtractor()
    parser.feed(raw)
    parser.close()
    return parser.text


# --- Markdown и нормализация --------------------------------------------------


def markdown_to_text(raw: str) -> str:
    """Убрать markdown-разметку, сохранив текст и структуру абзацев."""
    text = re.sub(r"!\[[^\]]*]\([^)]*\)", "", raw)  # картинки
    text = re.sub(r"\[([^\]]+)]\([^)]*\)", r"\1", text)  # ссылки -> текст
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)  # заголовки
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)  # жирный
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", text)  # курсив
    text = re.sub(r"`([^`]+)`", r"\1", text)  # инлайн-код
    text = re.sub(r"^\s*[-*+]\s+", "- ", text, flags=re.MULTILINE)  # списки
    text = re.sub(r"^\s*\d+\.\s+", "- ", text, flags=re.MULTILINE)  # нумерация
    text = re.sub(r"^>\s?", "", text, flags=re.MULTILINE)  # цитаты
    return text


def normalize_text(text: str) -> str:
    """Нормализовать юникод, пробелы, переносы и повторяющиеся абзацы."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ").replace("\u202f", " ")
    text = HYPHEN_BREAK_RE.sub("", text)
    text = CONTROL_RE.sub("", text)
    text = (
        text.replace("“", "«")
        .replace("”", "»")
        .replace("„", "«")
        .replace("–", "—")
        .replace("−", "—")
    )
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Повторяющиеся абзацы (в корпусе есть документы с продублированным абзацем).
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    seen: set[str] = set()
    unique: list[str] = []
    for paragraph in paragraphs:
        key = paragraph.lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(paragraph)
    return "\n".join(unique).strip()


# --- Очистка документа --------------------------------------------------------


def clean_document(raw: str, fmt: str) -> tuple[str, dict[str, object]]:
    """Очистить один раздел и вернуть (текст, флаги исправлений).

    Порядок важен: сначала снимаем разметку (иначе теги попадут в текст),
    потом чиним кодировку (до нормализации, иначе некорректную кодировку не распознать
    по доле кириллицы) и только затем нормализуем пробелы и переносы.
    Флаги нужны для отчёта «было → стало»: видно, что именно исправлено.
    """
    flags: dict = {}
    text = raw
    if fmt == "html" or HTML_TAG_RE.search(text):
        text = html_to_text(text)
        flags["html_stripped"] = True
    if fmt == "markdown" or re.search(r"(?m)^#{1,6}\s|\*\*", text):
        text = markdown_to_text(text)
        flags["markdown_stripped"] = True
    if looks_like_mojibake(text):
        text = demojibake(text)
        flags["mojibake_fixed"] = True
    before_hyphen = len(HYPHEN_BREAK_RE.findall(text))
    text = normalize_text(text)
    if before_hyphen:
        flags["hyphen_breaks_fixed"] = before_hyphen
    if "  " in raw or "\u00a0" in raw:
        flags["spaces_normalized"] = True
    return text, flags


# --- Аудит --------------------------------------------------------------------


def _char_stats(values: Iterable[int]) -> dict:
    data = sorted(values)
    if not data:
        return {}
    n = len(data)

    def q(p: float) -> int:
        return data[min(n - 1, int(round(p * (n - 1))))]

    return {
        "min": data[0],
        "p50": q(0.5),
        "p90": q(0.9),
        "max": data[-1],
        "mean": round(sum(data) / n, 1),
    }


def audit_corpus(docs: list[dict], count_tokens_fn: Callable[[str], int] = count_tokens) -> dict:
    """Посчитать эвристики качества данных — для сырого или очищенного корпуса.

    Признаки те, что просит задание: доля мусорных символов, остатки разметки,
    подозрительные длины, повторы (здесь — повторяющиеся абзацы внутри статьи;
    дубли между статьями ищет ``find_duplicate_groups``). Плюс кодировка,
    невидимые символы и переносы: они нашлись в корпусе, и без них мусор был
    бы недоучтён. Функция одна и та же до и после очистки, поэтому разница
    «было → стало» показывает именно эффект очистки.
    """
    n = len(docs)
    raw_texts = [d["raw"] for d in docs]
    char_lens = [len(t) for t in raw_texts]
    token_lens = [count_tokens_fn(t) for t in raw_texts]

    markup_docs = sum(1 for t in raw_texts if HTML_TAG_RE.search(t))
    moji_docs = sum(1 for t in raw_texts if looks_like_mojibake(t) or "Ð" in t)
    nbsp_docs = sum(1 for t in raw_texts if "\u00a0" in t)
    hyphen_docs = sum(1 for t in raw_texts if HYPHEN_BREAK_RE.search(t))
    control_chars = sum(len(CONTROL_RE.findall(t)) for t in raw_texts)
    suspicious_re = re.compile(r"[\x80-\x9f\ufffd\u2500-\u257f\ue000-\uf8ff]")
    junk_chars = sum(len(suspicious_re.findall(t)) for t in raw_texts)
    total_chars = max(1, sum(char_lens))
    repeated_paragraph_docs = 0
    for t in raw_texts:
        paragraphs = [p.strip().lower() for p in t.split("\n") if len(p.strip()) > 30]
        if len(paragraphs) != len(set(paragraphs)):
            repeated_paragraph_docs += 1
    short_docs = sum(1 for length in char_lens if length < 100)
    internal_docs = sum(1 for t in raw_texts if "внутренний документ" in t.lower())
    archive_docs = sum(
        1 for d in docs if "архив" in d["title"].lower() or "устарел" in d["raw"][:200].lower()
    )

    return {
        "n_docs": n,
        "categories": _counter(d["category"] for d in docs),
        "formats": _counter(d["format"] for d in docs),
        "chars": _char_stats(char_lens),
        "tokens": _char_stats(token_lens),
        "docs_with_html_markup": markup_docs,
        "docs_with_mojibake": moji_docs,
        "docs_with_nbsp": nbsp_docs,
        "docs_with_hyphen_breaks": hyphen_docs,
        "control_chars": control_chars,
        "junk_char_share_pct": round(100 * junk_chars / total_chars, 3),
        "docs_with_repeated_paragraphs": repeated_paragraph_docs,
        "docs_shorter_than_100_chars": short_docs,
        "internal_docs": internal_docs,
        "archive_docs": archive_docs,
    }


def _counter(values: Iterable[str]) -> dict:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


# --- Сборка корпуса -----------------------------------------------------------


def _normalize_for_dedup(text: str) -> str:
    """Нормализовать текст для сравнения дублей, не меняя текст документа.

    В корпусе встречаются гомоглифы: в одном из дублей латинские ``c``, ``e``,
    ``o``, ``p``, ``a`` стоят вместо кириллических. Визуально тексты совпадают,
    но Jaccard по словам почти нулевой. Для сравнения заменяем латинские
    двойники кириллицей, убираем пунктуацию и лишние пробелы.
    """
    normalized = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    normalized = normalized.translate(CONFUSABLES)
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _shingles(text: str, size: int = 5) -> set[str]:
    words = [word for word in _normalize_for_dedup(text).split() if len(word) >= 4]
    if len(words) < size:
        return set(words)
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def _sentence_key(sentence: str) -> str:
    """Ключ предложения для слияния дублей: без пунктуации и гомоглифов."""
    return re.sub(r"\s+", " ", _normalize_for_dedup(sentence)).strip()


def _merge_alias_texts(docs: list[Document], aliases: dict[int, int]) -> None:
    """Объединить тексты статей одной alias-группы, не потеряв ни одного факта.

    Дубли часто совпадают не полностью: у одной статьи может быть предложение,
    которого нет в другой. Поэтому собираем все предложения группы, повторы
    (в том числе с латинскими двойниками букв) отбрасываем по нормализованному
    ключу, а результат записываем в каждую статью группы.
    """
    groups: dict[int, list[Document]] = {}
    for doc in docs:
        if doc.flags.get("dropped"):
            continue
        groups.setdefault(aliases.get(doc.doc_id, doc.doc_id), []).append(doc)

    for canonical_id, group in groups.items():
        if len(group) < 2:
            continue
        canonical = next((doc for doc in group if doc.doc_id == canonical_id), group[0])
        seen: set[str] = set()
        merged: list[str] = []
        member_keys: dict[int, set[str]] = {}
        for doc in group:
            member_keys[doc.doc_id] = set()
            for sentence in re.split(r"(?<=[.!?…])\s+", doc.text):
                sentence = sentence.strip()
                key = _sentence_key(sentence)
                if not key:
                    continue
                member_keys[doc.doc_id].add(key)
                if key in seen:
                    continue
                seen.add(key)
                merged.append(sentence)
        merged_text = " ".join(merged)
        merged_keys = {_sentence_key(sentence) for sentence in merged}
        # Сводка для отчёта: сколько предложений было у каждой статьи, сколько
        # из них есть только у неё и сколько дошло до объединённого текста.
        canonical.flags["alias_merge"] = {
            "canonical": canonical.doc_id,
            "merged_sentences": len(merged),
            "merged_chars": len(merged_text),
            "members": [
                {
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "chars_before": len(doc.text),
                    "sentences": len(member_keys[doc.doc_id]),
                    "unique_sentences": len(
                        member_keys[doc.doc_id].difference(
                            *(keys for doc_id, keys in member_keys.items() if doc_id != doc.doc_id)
                        )
                    ),
                    "kept": len(member_keys[doc.doc_id] & merged_keys),
                }
                for doc in group
            ],
        }
        for doc in group:
            # Все alias-документы получают объединённый текст: в индекс можно
            # класть любой из них, факты не потеряются, а retrieval схлопнет
            # группу в один слот по alias_group.
            doc.text = merged_text
            if doc.doc_id != canonical.doc_id:
                doc.flags["merged_into"] = canonical.doc_id


def find_duplicate_groups(docs: list[Document], threshold: float = 0.8) -> dict[int, int]:
    """Свести почти-дубли в группы и вернуть отображение doc_id -> канонический doc_id.

    Удалять дубль нельзя: разметка запросов ссылается то на одну статью пары,
    то на другую — например, на 175 «Трансляция через Chromecast и AirPlay», а
    не на канон 77. Если удалить статью, на которую ссылается разметка, recall
    упадёт. Поэтому статьи группы получают общий текст (``_merge_alias_texts``),
    поиск оставляет в выдаче одну статью от группы, а метрики считают группу
    одним разделом.

    Сравниваем по шинглам из 5 слов (слова короче 4 букв пропускаем) после
    нормализации гомоглифов; дублями считаем пары с Jaccard не ниже
    ``threshold`` (0,8).
    """
    shingle_sets = {d.doc_id: _shingles(d.text) for d in docs}
    parent = {d.doc_id: d.doc_id for d in docs}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for i, left in enumerate(docs):
        for right in docs[i + 1 :]:
            a, b = shingle_sets[left.doc_id], shingle_sets[right.doc_id]
            if not a or not b:
                continue
            overlap = len(a & b) / len(a | b)
            if overlap >= threshold:
                union(left.doc_id, right.doc_id)

    return {doc_id: find(doc_id) for doc_id in parent}


PLACEHOLDER_TITLE_MARKERS = (
    "раздел в разработке",
    "статья обновляется",
    "раздел перенесён",
    "раздел справки (архив)",
    "схема разделов",
    "таблица совместимости (фрагмент)",
    "проверка вёрстки",
)
PLACEHOLDER_TEXT_MARKERS = (
    "страница не найдена",
    "раздел временно недоступен",
    "см. приложение 2",
    "здесь будет текст статьи",
    "не публиковать",
)


def is_placeholder(title: str, text: str) -> bool:
    """Служебная страница без ответа: близка ко всему, но не отвечает на вопросы."""
    lowered_title = title.lower()
    lowered_text = text.lower()
    return any(marker in lowered_title for marker in PLACEHOLDER_TITLE_MARKERS) or any(
        marker in lowered_text[:200] for marker in PLACEHOLDER_TEXT_MARKERS
    )


def build_corpus(
    raw_docs: list[dict],
    include_archive: bool = False,
    count_tokens_fn: Callable[[str], int] = count_tokens,
) -> tuple[list[Document], list[dict], dict[int, int]]:
    """Очистить корпус, отбросить мусор и разметить дубли.

    Возвращает (документы, отброшенные, alias-карта). Отброшенные документы
    остаются в отчёте: видно, что и почему выбросили.

    Правила отбраковки — только для того, что не является справочной статьёй:
    внутренние регламенты, служебные страницы без ответа («Раздел в разработке»), обрывки
    без текста и устаревший архив. Всё восстановимое (кодировка, разметка,
    переносы) чинится выше и остаётся в корпусе; почти-дубли не удаляются,
    а получают alias-группу.
    """
    docs: list[Document] = []
    dropped: list[dict] = []
    for item in raw_docs:
        text, flags = clean_document(item["raw"], item["format"])
        is_internal = "внутренний документ" in text.lower()
        is_archive = "архив" in item["title"].lower() or "статья устарела" in text[:200].lower()
        placeholder = is_placeholder(item["title"], text)
        flags.update({"is_internal": is_internal, "is_archive": is_archive, "is_placeholder": placeholder})

        reason = None
        letters = sum(ch.isalpha() for ch in text)
        token_count = count_tokens_fn(text)
        ends_with_sentence = text.rstrip().endswith((".", "!", "?", "…"))
        if is_internal:
            reason = "внутренний документ (не для публикации)"
        elif placeholder:
            reason = "служебная страница без ответа («раздел в разработке», «статья обновляется» и т.п.)"
        elif letters < 20:
            reason = "после очистки нет связного текста"
        # Порог «15 токенов без точки» выбран так, чтобы не выбросить короткий,
        # но законченный ответ («Если ошибка мешает просмотру…»): длина сама по
        # себе не признак мусора, признак — обрыв без конца предложения.
        elif token_count < 15 and not ends_with_sentence:
            reason = "обрывок без законченного предложения"
        elif is_archive and not include_archive:
            reason = "устаревшая статья (архив)"

        doc = Document(
            doc_id=item["doc_id"],
            title=item["title"],
            category=item["category"],
            format=item["format"],
            raw=item["raw"],
            text=text,
            flags=flags,
        )
        if reason:
            flags["dropped"] = True
            flags["drop_reason"] = reason
            dropped.append({"doc_id": doc.doc_id, "title": doc.title, "reason": reason})
        docs.append(doc)

    alive = [d for d in docs if not d.flags.get("dropped")]
    aliases = find_duplicate_groups(alive)
    groups: dict[int, list[int]] = {}
    for doc_id, canonical in aliases.items():
        groups.setdefault(canonical, []).append(doc_id)
    for doc in docs:
        doc.alias_group = aliases.get(doc.doc_id, doc.doc_id)
        if not doc.flags.get("dropped") and len(groups.get(doc.alias_group, [])) > 1:
            doc.flags["duplicate_group"] = groups[doc.alias_group]
    _merge_alias_texts(docs, aliases)
    return docs, dropped, aliases


def alias_groups_summary(docs: list[Document]) -> list[dict]:
    """Сводка по alias-группам: участники, их уникальные предложения и что сохранилось.

    Нужна, чтобы показать: одинаковые статьи («Чеки и история платежей» и
    «Квитанции и история оплат») объединены, а полезные факты каждой из них
    остались в общем тексте (``kept == sentences`` у каждого участника).
    """
    return [doc.flags["alias_merge"] for doc in docs if "alias_merge" in doc.flags]


def load_raw_dataset(path: Path) -> tuple[list[dict], list[dict]]:
    """Прочитать датасет ``filmoskop_kb.json``."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data["docs"], data["queries"]


def cleaning_examples(docs: list[Document], limit: int = 4) -> list[dict]:
    """Примеры «было → стало» для отчёта (только документы с исправлениями)."""
    examples = []
    for doc in docs:
        if not any(k in doc.flags for k in ("mojibake_fixed", "html_stripped", "hyphen_breaks_fixed")):
            continue
        examples.append(
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "flags": {k: v for k, v in doc.flags.items() if v and k.startswith(("mojibake", "html", "hyphen"))},
                "before": doc.raw[:180].replace("\n", " "),
                "after": doc.text[:180].replace("\n", " "),
                "chars_before": len(doc.raw),
                "chars_after": len(doc.text),
            }
        )
        if len(examples) >= limit:
            break
    return examples

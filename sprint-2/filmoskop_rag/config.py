"""Конфигурация проекта «RAG-ассистент поддержки онлайн-кинотеатра "Фильмоскоп"».

Все параметры собраны здесь, чтобы Jupyter Notebook и CLI работали с одними
значениями, а по ``outputs/report.json`` было видно, с каким конфигом получены
метрики. Модели, LLM и порог можно переопределить переменными окружения (см. ``.env.example``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = OUTPUTS_DIR / "cache"
DATASET_PATH = DATA_DIR / "filmoskop_kb.json"


def load_dotenv(path: Path) -> None:
    """Подхватить переменные из ``.env`` в корне проекта.

    Ключи LLM не должны попадать в код, поэтому их держат в ``.env`` (файл в
    ``.gitignore``). Формат простой: ``KEY=VALUE``, строки с ``#`` —
    комментарии, кавычки вокруг значения снимаются. Переменные, уже заданные
    в окружении, не перезаписываются (``setdefault``).
    """
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key:
            os.environ.setdefault(key, value)


load_dotenv(PROJECT_ROOT / ".env")

SEED = 42

# --- Корпус и чанкинг -------------------------------------------------------
# Урок «Чанкинг: как разбить документ для поиска»: размер чанка — в токенах,
# 512 — верхняя граница окна e5; перекрытие 10–20 % (50/512 ≈ 10 %) нужно,
# чтобы факт на стыке не потерялся ни в одном из соседних чанков.
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
# Порог «подозрительно короткого» чанка из урока: короче 100 токенов — обычно
# пара предложений. Это сигнал для глаза, а не фильтр: короткие законченные
# ответы в базе «Фильмоскопа» полезны и остаются в индексе.
MIN_CHUNK_TOKENS = 100

# --- Эмбеддинги и индекс ----------------------------------------------------
# Модель из уроков — intfloat/multilingual-e5-base (768). Если на CPU не хватает
# памяти, через EMBED_MODEL можно подставить e5-small, но порог тогда нужно
# подбирать заново: сходства у разных моделей разные.
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-base")
EMBED_DEVICE = os.getenv("EMBED_DEVICE", "auto")
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "32"))

# --- Поиск ------------------------------------------------------------------
# Урок «Retrieval-пайплайн»: генератору передают 3–5 чанков, а ищут с запасом
# (top-20), чтобы потом отсечь порогом и/или пересортировать реранкером.
TOP_K = 5
CANDIDATE_N = 20
# Порог не задаётся «на глаз»: он калибруется по распределению сходств
# (см. retrieval.calibrate_threshold). 0.0 — значит «до калибровки порога нет».
DEFAULT_THRESHOLD = float(os.getenv("RAG_THRESHOLD", "0.0"))
# Урок «Генерация ответа и гибридный поиск»: RRF с константой 60, BM25 с
# k1 = 1.2–1.5 и b = 0.75, по 15 кандидатов с каждой ветки.
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75
HYBRID_CANDIDATES = 15

# --- Реранкер (вторая ступень поиска) ---------------------------------------
# Мультиязычный cross-encoder из урока «Bi-encoder vs cross-encoder».
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "1") == "1"
RERANK_BATCH_SIZE = int(os.getenv("RERANK_BATCH_SIZE", "32"))

# --- Генерация --------------------------------------------------------------
# temperature = 0 — требование задания и урока: ответ должен быть
# воспроизводимым, «творчество» модели здесь только вредит.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "200"))
# Эксперимент с лимитом длины ответа: итоговая конфигурация и gold context
# прогоняются ещё раз с этим max_tokens, остальное без изменений. Так видно,
# сколько ошибок даёт обрыв ответа, а не сама модель. 0 — эксперимент выключен.
MAX_TOKENS_EXPERIMENT = int(os.getenv("MAX_TOKENS_EXPERIMENT", "512"))
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))
LLM_MODE = os.getenv("LLM_MODE", "auto")  # режимы: auto | stub | api

# Фраза отказа одна на весь проект: её требует промпт, её же возвращает
# StubLLM, и только по ней считается «уместный отказ» на gap-запросах.
REFUSAL_PHRASE = "В базе знаний ответа нет"

# --- Оценка -----------------------------------------------------------------
# Урок «Итоговый анализ»: 10 000 итераций парного бутстрапа, перцентили
# 2,5/97,5. Пороги судьи из урока «Метрики генерации»: faithfulness < 4 и
# answer relevance < 3 — это уже подозрительно, а не «средненько».
BOOTSTRAP_ROUNDS = 10_000
FAITHFULNESS_THRESHOLD = 4  # ниже 4 — «недостоверно»
RELEVANCE_THRESHOLD = 3  # ниже 3 — «не по вопросу»

# Целевые ориентиры из задания: по ним вердикт отвечает, достигнута ли цель.
RECALL_TARGET = 0.85
CORRECTNESS_TARGET = 0.90

CATEGORIES = [
    "Подписка и оплата",
    "Устройства и качество",
    "Ошибки воспроизведения",
    "Аккаунт и профили",
    "Функции и контент",
]

CATEGORY_FILTER_DEMO = "Подписка и оплата"
QUERY_KINDS = ["exact", "semantic", "multi", "gap"]


@dataclass(frozen=True)
class RunConfig:
    """Зафиксированный конфиг прогона: попадает в report.json."""

    chunk_strategy: str = "sentence"
    chunk_size: int = CHUNK_SIZE
    chunk_overlap: int = CHUNK_OVERLAP
    embed_model: str = EMBED_MODEL
    top_k: int = TOP_K
    threshold: float = DEFAULT_THRESHOLD
    retrieval_mode: str = "dense"  # режимы: dense | hybrid | dense+rerank | hybrid+rerank
    seed: int = SEED
    llm_mode: str = LLM_MODE
    llm_model: str = LLM_MODEL or "stub"
    extras: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "chunk_strategy": self.chunk_strategy,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "embed_model": self.embed_model,
            "top_k": self.top_k,
            "threshold": round(self.threshold, 4),
            "retrieval_mode": self.retrieval_mode,
            "seed": self.seed,
            "llm_mode": self.llm_mode,
            "llm_model": self.llm_model,
            **self.extras,
        }


def ensure_dirs() -> None:
    """Создать каталоги outputs/ и outputs/cache/, если их нет."""
    for path in (OUTPUTS_DIR, CACHE_DIR):
        path.mkdir(parents=True, exist_ok=True)

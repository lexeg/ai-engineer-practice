"""RAG-ассистент поддержки онлайн-кинотеатра «Фильмоскоп» (проект спринта 2).

Модули идут в порядке этапов задания:
    * ``data`` — загрузка, аудит и очистка корпуса;
    * ``tokenization``, ``chunking`` — подсчёт токенов и две стратегии нарезки;
    * ``embeddings``, ``index`` — эмбеддинги e5 и точный векторный индекс;
    * ``retrieval`` — плотный и гибридный поиск, реранкер, калибровка порога;
    * ``prompts``, ``llm``, ``generation`` — промпты, клиент LLM и сборка ответа;
    * ``judge``, ``evaluation`` — LLM-судья, метрики, профиль, бутстрап;
    * ``pipeline`` — функции отдельных этапов;
    * ``run`` — полный прогон и сборка ``outputs/report.json``;
    * ``cli``, ``reporting`` — командная строка и текстовые таблицы.
"""

from __future__ import annotations

__version__ = "1.0.0"

__all__ = [
    "config",
    "data",
    "chunking",
    "embeddings",
    "index",
    "retrieval",
    "llm",
    "generation",
    "judge",
    "evaluation",
    "pipeline",
]

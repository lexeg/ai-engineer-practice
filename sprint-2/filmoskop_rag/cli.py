"""Командная строка проекта.

Команды повторяют этапы задания и служат точками входа для проверяющего:

    python -m filmoskop_rag.cli all        # все шесть этапов + report.json
    python -m filmoskop_rag.cli audit      # только этап 1: «было → стало»
    python -m filmoskop_rag.cli ask "…"    # один вопрос через полный пайплайн
    python -m filmoskop_rag.cli llm-check  # проверка доступа к LLM

``ask`` удобно показывать на защите: видно и найденные разделы со сходствами,
и ответ, и сработал ли отказ.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

from . import config, reporting
from .run import run_all


def translate_argparse_error(message: str) -> str:
    """Перевести типовые сообщения argparse на русский.

    Сам argparse печатает ошибки по-английски; для проверяющего это
    пользовательский текст, поэтому переводим частые случаи, а нестандартные
    оставляем как есть — важно не потерять суть ошибки.
    """
    rules = [
        (
            r"argument (.+?): invalid choice: (.+?) \(choose from (.+)\)",
            r"аргумент \1: недопустимое значение: \2 (допустимо: \3)",
        ),
        (r"the following arguments are required: (.+)", r"не указаны обязательные аргументы: \1"),
        (r"unrecognized arguments: (.+)", r"неизвестные аргументы: \1"),
        (r"invalid choice: (.+?) \(choose from (.+)\)", r"недопустимое значение: \1 (допустимо: \2)"),
        (r"argument (.+?): expected one argument", r"аргумент \1: ожидалось значение"),
        (r"argument (.+?): invalid .+ value: (.+)", r"аргумент \1: недопустимое значение: \2"),
        (r"^argument (.+?): (.+)$", r"аргумент \1: \2"),
    ]
    for pattern, replacement in rules:
        if re.search(pattern, message):
            return re.sub(pattern, replacement, message)
    return message


class RussianHelpFormatter(argparse.HelpFormatter):
    """Русские подписи в справке: argparse по умолчанию печатает «usage:»/«options:»."""

    def add_usage(self, usage, actions, groups, prefix=None):
        return super().add_usage(usage, actions, groups, prefix or "использование: ")


class RussianArgumentParser(argparse.ArgumentParser):
    """Парсер с русскими заголовками разделов справки и префиксом ошибки."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("formatter_class", RussianHelpFormatter)
        super().__init__(*args, **kwargs)
        self._positionals.title = "позиционные аргументы"
        self._optionals.title = "опции"

    def error(self, message: str) -> None:
        """Ошибка аргументов с русским префиксом и переводом типовых сообщений."""
        self.print_usage(sys.stderr)
        self.exit(2, f"ошибка аргументов: {translate_argparse_error(message)}\n")


def cmd_all(args: argparse.Namespace) -> int:
    """Полный прогон всех этапов и запись отчёта."""
    result = run_all(strategy=args.strategy, write=True)
    verdict = result.report["verdict"]
    print("Прогон завершён за", result.elapsed_sec, "с")
    print(reporting.kv_block(
        "Итог",
        {
            "recall@5 baseline": verdict["actual"]["recall_at_5_baseline"],
            "recall@5 final": verdict["actual"]["recall_at_5_final"],
            "correctness": verdict["actual"]["correctness"],
            "уместных отказов": verdict["actual"]["proper_refusals"],
        },
    ))
    print("Отчёт:", config.OUTPUTS_DIR / "report.json")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    """Ответить на один вопрос через готовый пайплайн."""
    from .embeddings import E5Embedder
    from .generation import GroundedGenerator
    from .llm import get_llm
    from .pipeline import build_experiment, make_retriever, prepare_corpus

    corpus = prepare_corpus()
    experiment = build_experiment(corpus, strategy=args.strategy)
    retriever = make_retriever(experiment, E5Embedder())
    result = retriever.retrieve(args.query, k=args.k, mode=args.mode, threshold=args.threshold)
    print("Найденные разделы:")
    for rank, hit in enumerate(result.hits, start=1):
        print(f"  {rank}. {hit.score:.3f} | {hit.chunk.title} | {hit.chunk.text[:100]}")
    generator = GroundedGenerator(retriever, get_llm())
    answer = generator.answer(args.query, k=args.k, mode=args.mode, threshold=args.threshold)
    print("\nОтвет:", answer.text)
    print("Отказ:", answer.refused, "| вид ответа:", answer.refusal_kind, "| оборван:", answer.truncated)
    return 0


def cmd_llm_check(args: argparse.Namespace) -> int:
    """Проверить доступ к LLM одним коротким запросом про ошибку P-102."""
    from .llm import get_llm, is_api_configured

    if not is_api_configured():
        print("LLM не настроена: LLM_BASE_URL/LLM_API_KEY/LLM_MODEL пусты.")
        print("LLM не настроена: используется offline fallback StubLLM. Инструкция: docs/LLM_SETUP.md")
        return 1
    llm = get_llm("api")
    messages = [
        {"role": "system", "content": "Ты — ассистент поддержки. Отвечай кратко."},
        {"role": "user", "content": "Ошибка P-102: что она означает? Если не знаешь — скажи «В базе знаний ответа нет»."},
    ]
    answer = llm.complete(messages, temperature=0.0, max_tokens=120)
    print("OK | модель:", llm.name)
    print("Ответ:", answer)
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    """Показать аудит корпуса до и после очистки."""
    from .pipeline import prepare_corpus

    corpus = prepare_corpus()
    for label, audit in (("до очистки", corpus.audit_before), ("после очистки", corpus.audit_after)):
        print(f"\n=== {label} ===")
        print(json.dumps({k: v for k, v in audit.items() if k != "categories"}, ensure_ascii=False, indent=2))
    print("\nОтброшено:", len(corpus.dropped))
    for item in corpus.dropped:
        print(f"  {item['doc_id']}: {item['title']} — {item['reason']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI."""
    parser = RussianArgumentParser(
        prog="filmoskop_rag",
        description="RAG-ассистент «Фильмоскоп»: поиск по базе знаний и ответ с отказом",
        add_help=False,
    )
    parser.add_argument("-h", "--help", action="help", help="показать эту справку и выйти")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=RussianArgumentParser, title="команды")

    p_all = sub.add_parser("all", help="полный прогон и отчёт")
    p_all.add_argument("--strategy", default="sentence", choices=["fixed", "sentence"])
    p_all.set_defaults(func=cmd_all)

    p_ask = sub.add_parser("ask", help="ответ на один вопрос")
    p_ask.add_argument("query")
    p_ask.add_argument("--k", type=int, default=config.TOP_K)
    p_ask.add_argument("--mode", default="dense")
    p_ask.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD)
    p_ask.add_argument("--strategy", default="sentence", choices=["fixed", "sentence"])
    p_ask.set_defaults(func=cmd_ask)

    p_check = sub.add_parser("llm-check", help="проверить доступ к LLM")
    p_check.set_defaults(func=cmd_llm_check)

    p_audit = sub.add_parser("audit", help="аудит корпуса")
    p_audit.set_defaults(func=cmd_audit)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

"""Текстовые таблицы для Jupyter Notebook и CLI: без pandas и лишних зависимостей."""

from __future__ import annotations

from typing import Iterable, Sequence


def pct(value: float, digits: int = 3) -> str:
    """Отформатировать метрику в русской десятичной записи."""
    if value is None:
        return "—"
    if abs(value) >= 10:  # большие числа (размер чанка, длина ответа) — с одним знаком: «199,7», а не «199,700»
        return f"{value:.1f}".replace(".", ",")
    return f"{value:.{digits}f}".replace(".", ",")


def table(rows: Sequence[dict], columns: Sequence[tuple[str, str]], max_width: int = 46) -> str:
    """Собрать ASCII-таблицу: columns = [(ключ, заголовок)]."""
    headers = [label for _, label in columns]
    body: list[list[str]] = []
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row.get(key, "")
            if isinstance(value, float):
                cell = pct(value)
            elif value is None:
                cell = "—"
            else:
                cell = str(value).replace("\n", " ")
            if len(cell) > max_width:
                cell = cell[: max_width - 1] + "…"
            cells.append(cell)
        body.append(cells)
    widths = [max(len(headers[i]), *(len(r[i]) for r in body)) if body else len(headers[i]) for i in range(len(headers))]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def render(cells: Iterable[str]) -> str:
        return "| " + " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells)) + " |"

    out = [line, render(headers), line]
    out.extend(render(cells) for cells in body)
    out.append(line)
    return "\n".join(out)


def kv_block(title: str, values: dict) -> str:
    """Блок «ключ: значение» для пояснений под таблицей."""
    lines = [f"{title}:"]
    for key, value in values.items():
        shown = pct(value) if isinstance(value, float) else value
        lines.append(f"  {key}: {shown}")
    return "\n".join(lines)

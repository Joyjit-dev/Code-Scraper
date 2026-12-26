"""Turn OCR boxes into text laid out on a monospace character grid.

Code on screen is monospace: indentation is simply "how many characters to the
left did this line start". Deriving that from a token's left edge is what makes
the reconstructed file keep its structure instead of becoming a flat transcript.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from statistics import median

import numpy as np

from .ocr.base import OcrLine

_LEADING_NUMBER = re.compile(r"^\s*(\d{1,4})(?=\s|$|\D)")


@dataclass
class Row:
    """One visual line: the OCR tokens whose vertical centres line up."""

    lines: list[OcrLine] = field(default_factory=list)
    y: float = 0.0

    @property
    def height(self) -> float:
        heights = [ln.height for ln in self.lines if ln.height]
        return median(heights) if heights else 12.0

    @property
    def x0(self) -> float:
        return min((ln.box[0] for ln in self.lines if ln.box), default=0.0)

    @property
    def x1(self) -> float:
        return max((ln.box[2] for ln in self.lines if ln.box), default=0.0)

    @property
    def text(self) -> str:
        return " ".join(ln.text.strip() for ln in self.lines)

    @property
    def confidence(self) -> float:
        if not self.lines:
            return 0.0
        return sum(ln.confidence for ln in self.lines) / len(self.lines)


def group_rows(lines: list[OcrLine], *, tolerance: float | None = None) -> list[Row]:
    """Cluster tokens into visual lines by vertical centre, then left-to-right."""
    boxed = [ln for ln in lines if ln.box]
    if not boxed:
        return [Row([ln], float(i)) for i, ln in enumerate(lines)]

    heights = [ln.height for ln in boxed if ln.height > 1]
    tol = (
        tolerance
        if tolerance is not None
        else max(3.0, 0.55 * (median(heights) if heights else 12.0))
    )

    rows: list[Row] = []
    for line in sorted(boxed, key=lambda ln: (ln.y_center, ln.box[0])):
        for row in rows:
            if abs(row.y - line.y_center) <= tol:
                row.lines.append(line)
                row.y = sum(ln.y_center for ln in row.lines) / len(row.lines)
                break
        else:
            rows.append(Row([line], line.y_center))

    for row in rows:
        row.lines.sort(key=lambda ln: ln.box[0])
    rows.sort(key=lambda r: r.y)
    return rows


def leading_number(text: str) -> int | None:
    """The number a gutter row starts with (``'19'`` or ``'20 del x'``)."""
    match = _LEADING_NUMBER.match(text or "")
    if not match:
        return None
    value = int(match.group(1))
    return value if value >= 0 else None


def consecutive_run(found: list[tuple[float, int]]) -> list[tuple[float, int]]:
    """Longest run of entries whose numbers increase by exactly one."""
    best: list[tuple[float, int]] = []
    run: list[tuple[float, int]] = []
    for item in sorted(found, key=lambda entry: entry[0]):
        if run and item[1] == run[-1][1] + 1:
            run.append(item)
        else:
            run = [item]
        if len(run) > len(best):
            best = list(run)
    return best


def read_numbers(rows: list[Row], *, scale: float = 1.0) -> list[tuple[float, int]]:
    """``[(y in source pixels, line number)]`` from OCR'd gutter rows."""
    found: list[tuple[float, int]] = []
    for row in rows:
        if not row.lines:
            continue
        value = leading_number(row.lines[0].text)
        if value is None:
            continue
        if len(row.lines) > 1:
            # A merged "20 del x" box is still a gutter row; a real code line
            # starting with a number would be followed far more text.
            tail = " ".join(ln.text for ln in row.lines[1:])
            if len(tail.strip()) > 12:
                continue
        found.append((row.y / max(scale, 1e-6), value))
    return consecutive_run(found)


def estimate_char_width(rows: list[Row]) -> float:
    """Pixels per character, fitted across rows (OCR boxes add a constant pad)."""
    lengths: list[float] = []
    widths: list[float] = []
    for row in rows:
        for line in row.lines:
            text = line.text.strip()
            if len(text) < 6 or not line.box:
                continue
            lengths.append(float(len(text)))
            widths.append(line.width)

    ratios = [w / n for n, w in zip(lengths, widths) if n > 0]
    if not ratios:
        for row in rows:
            for line in row.lines:
                text = line.text.strip()
                if len(text) >= 2 and line.box:
                    ratios.append(line.width / len(text))
        return max(4.0, median(ratios)) if ratios else 9.0

    rough = median(ratios)
    if len(lengths) >= 3:
        mx = sum(lengths) / len(lengths)
        my = sum(widths) / len(widths)
        denom = sum((n - mx) ** 2 for n in lengths)
        if denom > 0:
            slope = sum((n - mx) * (w - my) for n, w in zip(lengths, widths)) / denom
            if 0.5 * rough <= slope <= 1.7 * rough:
                return max(4.0, slope)
    return max(4.0, rough)


def assemble_row(
    tokens: list[OcrLine],
    *,
    char_w: float,
    origin_x: float = 0.0,
    snap_indent: int = 0,
) -> str:
    """Indentation from the first token's left edge, then the tokens in order.

    ``snap_indent`` rounds the indent to that many spaces when it is within one
    character of a multiple. Editors indent by 4, while the pixels-per-character
    estimate is off by a fraction, so ``4`` spaces can measure as ``3``; three
    spaces break Python, where indentation *is* the syntax.
    """
    cleaned = [
        (token.box[0], token.box[2], token.text.strip())
        for token in tokens
        if token.box and token.text.strip()
    ]
    if not cleaned:
        return ""
    cleaned.sort()

    indent = int(round((cleaned[0][0] - origin_x) / max(char_w, 1.0)))
    if snap_indent > 0 and indent >= 2:
        nearest = int(round(indent / snap_indent)) * snap_indent
        if abs(indent - nearest) <= 1:
            indent = nearest
    out = [cleaned[0][2]]
    last_x1 = cleaned[0][1]
    for x0, _x1, text in cleaned[1:]:
        # OCR occasionally splits one word across boxes; those touch, so join
        # them directly rather than inserting a space that is not in the code.
        if x0 - last_x1 >= 0.4 * char_w:
            out.append(" ")
        out.append(text)
    return " " * max(0, indent) + "".join(out).rstrip()


def find_column_gap(mask: np.ndarray, *, max_x: int, min_width: int = 3) -> tuple[int, int] | None:
    """Widest fully empty column run in the left part of a text mask.

    That run is the space between the line-number gutter and the code, so its
    right edge is where character column 0 starts.
    """
    height, width = mask.shape
    if height < 4:
        return None
    limit = max(1, min(max_x, width - 1))
    columns = mask.sum(axis=0)

    runs: list[tuple[int, int]] = []
    start: int | None = None
    for x in range(limit):
        if columns[x] == 0:
            if start is None:
                start = x
        elif start is not None:
            if x - start >= min_width:
                runs.append((start, x))
            start = None
    if start is not None and limit - start >= min_width:
        runs.append((start, limit))
    if not runs:
        return None

    # Leftmost run that has real text on both sides: the leading padding of a
    # region is empty too, but there is nothing to its left.
    for run in sorted(runs, key=lambda item: item[0]):
        if run[0] < 2:
            continue
        if mask[:, : run[0]].sum() < 20 or mask[:, run[1] :].sum() < 50:
            continue
        return run
    return None


__all__ = [
    "Row",
    "assemble_row",
    "consecutive_run",
    "estimate_char_width",
    "find_column_gap",
    "group_rows",
    "leading_number",
    "read_numbers",
]

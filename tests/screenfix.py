"""Render a fake coding-tutorial screen, plus an honest fake OCR over it.

The renderer mimics the layout these tutorials share: title bar, file explorer,
VS Code-style editor with a line-number gutter, an embedded terminal, a webcam
bubble and a caption strip. Tests use it to exercise region detection and code
reconstruction without depending on a real video.

``LayoutOcr`` is a stand-in for a real OCR engine: the *text* comes from the
known layout, but the *geometry* (which rows exist, where glyphs start) is
measured from the pixels it is handed, so indentation and blank lines are
recovered the same way they are in production.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ytframe_ocr.ocr.base import BaseOcr, OcrLine

FONT_PATH = Path(__file__).with_name("fixtures") / "DejaVuSansMono.ttf"

TITLE = "Data Structures & Algorithms using Python"
SIDEBAR = [
    "DATA STRUCTURES & AL",
    "Complexity Analysis",
    "Data Structures",
    "Hashing",
    "  beg.py",
    "  dict.py",
]
TERMINAL = [
    "sagar@MacBook-Pro Data Structures % python3 dict.py",
    "True",
    "{'ravi@gmail.com': 'Ravi Sharma', 'priya@gmail.com': 'Priya Sharma'}",
    "dict_keys(['ravi@gmail.com', 'priya@gmail.com'])",
    "dict_values(['Ravi Sharma', 'Priya Sharma'])",
]
CAPTION = "Structures and Algorithms using Python | Full Course | DSA"

EDITOR_X, EDITOR_Y = 328, 63
GUTTER_WIDTH = 58
CODE_OFFSET = 74
LINE_PITCH = 33
CODE_FONT = 20

_FONTS: dict[int, ImageFont.FreeTypeFont] = {}


def _font(size: int) -> ImageFont.FreeTypeFont:
    if size not in _FONTS:
        _FONTS[size] = ImageFont.truetype(str(FONT_PATH), size)
    return _FONTS[size]


def char_width(size: int = CODE_FONT) -> float:
    return _font(size).getlength("M")


@dataclass
class LayoutRow:
    number: int
    text: str
    y_top: int

    @property
    def y_center(self) -> int:
        return self.y_top + LINE_PITCH // 2


@dataclass
class Layout:
    size: tuple[int, int] = (1280, 720)
    region: tuple[int, int, int, int] = (0, 0, 1, 1)
    gutter_width: int = GUTTER_WIDTH
    code_x: int = 0
    char_w: float = 12.0
    pitch: int = LINE_PITCH
    font_size: int = CODE_FONT
    rows: list[LayoutRow] = field(default_factory=list)

    def row_for_y(self, y: float, tolerance: float = LINE_PITCH * 0.6) -> LayoutRow | None:
        best = None
        best_delta = tolerance
        for row in self.rows:
            delta = abs(row.y_center - y)
            if delta <= best_delta:
                best, best_delta = row, delta
        return best


def render_screen(
    code_lines: list[str],
    *,
    first_number: int = 1,
    size: tuple[int, int] = (1280, 720),
) -> tuple[np.ndarray, Layout]:
    """Draw a whole tutorial screen and describe where the editor text is."""
    width, height = size
    image = Image.new("RGB", size, (18, 18, 18))
    draw = ImageDraw.Draw(image)

    # title bar
    draw.rectangle((0, 0, width, 36), fill=(43, 43, 43))
    draw.text((380, 9), TITLE, font=_font(15), fill=(208, 208, 208))
    draw.rectangle((0, 36, 250, height), fill=(28, 28, 28))
    for i, entry in enumerate(SIDEBAR):
        colour = (200, 200, 200) if not entry.startswith("  ") else (150, 150, 150)
        draw.text((16, 70 + i * 46), entry, font=_font(15), fill=colour)

    rows: list[LayoutRow] = []
    for index, line in enumerate(code_lines):
        y_top = EDITOR_Y + index * LINE_PITCH
        rows.append(LayoutRow(first_number + index, line, y_top))

    editor_height = 22 + len(rows) * LINE_PITCH
    draw.rectangle(
        (EDITOR_X - 6, EDITOR_Y - 6, EDITOR_X + 614, EDITOR_Y + editor_height),
        fill=(30, 30, 30),
    )
    for row in rows:
        number = str(row.number)
        number_width = draw.textlength(number, font=_font(18))
        draw.text(
            (EDITOR_X + GUTTER_WIDTH - 8 - number_width, row.y_top + 5),
            number,
            font=_font(18),
            fill=(110, 110, 122),
        )
        if row.text.strip():
            draw.text(
                (EDITOR_X + CODE_OFFSET, row.y_top + 4),
                row.text,
                font=_font(CODE_FONT),
                fill=(212, 212, 212),
            )

    # terminal panel below the editor
    draw.rectangle((340, 470, 1160, 690), fill=(23, 23, 23))
    for i, line in enumerate(TERMINAL):
        draw.text((352, 484 + i * 20), line, font=_font(14), fill=(200, 200, 200))

    # webcam bubble: a photo, i.e. no regular text rows
    bubble = np.zeros((200, 200, 3), dtype=np.uint8)
    gradient = np.linspace(40, 150, 200, dtype=np.uint8)
    bubble[..., 0] = gradient[:, None]
    bubble[..., 1] = gradient[None, :]
    bubble[..., 2] = 90
    rng = np.random.default_rng(7)
    bubble = np.clip(bubble.astype(np.int16) + rng.integers(-18, 18, bubble.shape), 0, 255)
    image.paste(Image.fromarray(bubble.astype(np.uint8)), (1040, 180))

    # burned-in caption strip
    draw.rectangle((0, 692, width, height), fill=(10, 10, 10))
    draw.text((6, 700), CAPTION, font=_font(16), fill=(245, 245, 245))

    region = (EDITOR_X - 6, EDITOR_Y - 6, GUTTER_WIDTH + CODE_OFFSET + 540, editor_height)
    layout = Layout(
        size=size,
        region=region,
        gutter_width=GUTTER_WIDTH,
        code_x=EDITOR_X + CODE_OFFSET,
        char_w=char_width(CODE_FONT),
        pitch=LINE_PITCH,
        font_size=CODE_FONT,
        rows=rows,
    )
    return np.asarray(image), layout


def _ink_rows(image: np.ndarray, threshold: int = 70) -> tuple[list[tuple[int, int]], np.ndarray]:
    ink = image.max(axis=2) > threshold
    activity = ink.sum(axis=1) > 0
    bands: list[tuple[int, int]] = []
    start: int | None = None
    for y, on in enumerate(activity):
        if on and start is None:
            start = y
        elif not on and start is not None:
            if y - start >= 4:
                bands.append((start, y))
            start = None
    if start is not None and len(activity) - start >= 4:
        bands.append((start, len(activity)))
    return bands, ink


class LayoutOcr(BaseOcr):
    """Fake OCR: exact text from the layout, real pixel geometry."""

    name = "layout"

    def __init__(
        self,
        layout: Layout,
        *,
        gutter: bool | None = None,
        transform=None,
    ):
        super().__init__()
        self.layout = layout
        self.gutter = gutter  # None = decide from the image it is given
        self.transform = transform
        self.calls = 0

    def read(self, image: np.ndarray) -> list[OcrLine]:
        self.calls += 1
        height = image.shape[0]
        scale = height / max(1, self.layout.region[3])
        y_origin = self.layout.region[1]
        gutter = self.gutter
        if gutter is None:
            # A gutter strip is a narrow slice of the region; the code column is not.
            visible_width = image.shape[1] / scale
            gutter = visible_width <= 0.35 * self.layout.region[2]
        bands, ink = _ink_rows(image)

        lines: list[OcrLine] = []
        for top, bottom in bands:
            y_center = y_origin + ((top + bottom) / 2) / scale
            row = self.layout.row_for_y(y_center, tolerance=self.layout.pitch * 0.45)
            if row is None:
                continue
            text = str(row.number) if gutter else row.text.strip()
            if not text:
                continue
            if self.transform is not None:
                text = self.transform(text)
            columns = np.flatnonzero(ink[top:bottom].any(axis=0))
            if columns.size == 0:
                continue
            x0 = float(columns[0])
            x1 = float(columns[-1]) + 1
            lines.append(OcrLine(text, 0.95, (x0, float(top), x1, float(bottom))))
        return lines

    def gutter_reader(self) -> "LayoutOcr":
        return LayoutOcr(self.layout, gutter=True, transform=self.transform)


class ScreenOcr(LayoutOcr):
    """LayoutOcr whose layout can be swapped between frames (scrolling)."""

    def __init__(self, layout: Layout):
        super().__init__(layout)


def expected_text(code_lines: list[str]) -> str:
    return "\n".join(code_lines) + "\n"


__all__ = [
    "Layout",
    "LayoutOcr",
    "LayoutRow",
    "char_width",
    "expected_text",
    "render_screen",
]

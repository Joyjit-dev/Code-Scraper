"""Locate the code editor pane inside a screen recording.

A tutorial frame is a collage: title bar, file explorer, the editor, a terminal,
a webcam bubble, maybe captions. Only the editor holds the code, so code mode
finds it structurally instead of trusting coordinates:

* text is found by local contrast (works on dark *and* light themes),
* neighbouring text rows are grouped into blocks whose line pitch is regular
  (a terminal and an editor are regular; a webcam or a talking head is not),
* the editor is the best-scoring block that also has a line-number gutter,
  which is what separates it from a terminal full of output.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .codelayout import find_column_gap, group_rows, read_numbers
from .ocr.base import BaseOcr
from .util import log


@dataclass
class Region:
    x: int
    y: int
    w: int
    h: int
    rows: int = 0
    pitch: float = 0.0
    has_gutter: bool = False

    @property
    def crop(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    def __str__(self) -> str:
        return f"{self.x},{self.y},{self.w},{self.h}"


@dataclass
class _Band:
    y0: int
    y1: int
    x0: int
    x1: int

    @property
    def height(self) -> int:
        return self.y1 - self.y0


@dataclass
class _Block:
    bands: list[_Band] = field(default_factory=list)

    # -- geometry -----------------------------------------------------------
    @property
    def y0(self) -> int:
        return self.bands[0].y0

    @property
    def y1(self) -> int:
        return self.bands[-1].y1

    @property
    def x0(self) -> int:
        return min(b.x0 for b in self.bands)

    @property
    def x1(self) -> int:
        return max(b.x1 for b in self.bands)

    @property
    def rows(self) -> int:
        return len(self.bands)

    @property
    def deltas(self) -> list[int]:
        return [b.y0 - a.y0 for a, b in zip(self.bands, self.bands[1:])]

    @property
    def pitch(self) -> float:
        deltas = self.deltas
        if not deltas:
            return float(self.bands[-1].height) * 1.15 if self.bands else 0.0
        return float(np.median(deltas))

    @property
    def regularity(self) -> float:
        """1.0 = perfectly even line pitch."""
        deltas = self.deltas
        if len(deltas) < 2:
            return 0.35
        mean = float(np.mean(deltas))
        if mean <= 0:
            return 0.0
        return max(0.0, 1.0 - min(1.0, float(np.std(deltas)) / mean))

    def can_absorb(self, band: _Band) -> bool:
        gap = band.y0 - self.y1
        pitch = self.pitch
        if gap < -2 or pitch <= 0:
            return False
        if gap > 1.2 * pitch:
            return False
        overlap = min(self.x1, band.x1) - max(self.x0, band.x0)
        span = min(self.x1 - self.x0, band.x1 - band.x0)
        if span <= 0 or overlap / span < 0.35:
            return False
        return True

    def add(self, band: _Band) -> None:
        self.bands.append(band)

    @property
    def score(self) -> float:
        if self.rows < 3:
            return 0.0
        width = max(1, self.x1 - self.x0)
        return self.rows * self.regularity * (width ** 0.5)


def _gray(image: np.ndarray) -> np.ndarray:
    data = image.astype(np.float32)
    if data.ndim == 2:
        return data
    return data[..., 0] * 0.299 + data[..., 1] * 0.587 + data[..., 2] * 0.114


def _local_mean(gray: np.ndarray, radius: int) -> np.ndarray:
    h, w = gray.shape
    integral = np.zeros((h + 1, w + 1), dtype=np.float64)
    integral[1:, 1:] = gray.cumsum(0).cumsum(1)

    ys = np.arange(h)
    xs = np.arange(w)
    y0 = np.clip(ys - radius, 0, h)
    y1 = np.clip(ys + radius + 1, 0, h)
    x0 = np.clip(xs - radius, 0, w)
    x1 = np.clip(xs + radius + 1, 0, w)

    total = (
        integral[np.ix_(y1, x1)]
        - integral[np.ix_(y0, x1)]
        - integral[np.ix_(y1, x0)]
        + integral[np.ix_(y0, x0)]
    )
    count = np.outer(y1 - y0, x1 - x0).astype(np.float64)
    return total / np.maximum(count, 1.0)


def text_mask(image: np.ndarray, *, radius: int = 9, delta: float = 22.0) -> np.ndarray:
    """Pixels that stand out from their surroundings: glyphs, on any theme."""
    gray = _gray(image)
    return np.abs(gray - _local_mean(gray, radius)) > delta


def _row_runs(row: np.ndarray, gap: int) -> list[tuple[int, int]]:
    """Ink runs in one pixel row, tolerating gaps smaller than ``gap``."""
    xs = np.flatnonzero(row)
    if xs.size == 0:
        return []
    splits = np.flatnonzero(np.diff(xs) > gap)
    starts = np.concatenate(([0], splits + 1))
    ends = np.concatenate((splits, [xs.size - 1]))
    return [(int(xs[s]), int(xs[e]) + 1) for s, e in zip(starts, ends)]


def ink_blobs(mask: np.ndarray, *, gap: int = 6, row_gap: int = 2) -> list[tuple[int, int, int, int]]:
    """Connected ink components as ``(x0, y0, x1, y1)`` boxes.

    Row activity alone is not enough: a sidebar and an editor share every row,
    so their text would fuse into one band. Grouping *runs* keeps separate
    things separate.
    """
    parent: dict[int, int] = {}

    def find(key: int) -> int:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    items: list[tuple[int, int, int, int]] = []
    active: list[tuple[int, int, int, int]] = []
    next_key = 0

    for y in range(mask.shape[0]):
        active = [item for item in active if y - item[0] <= row_gap]
        fresh: list[tuple[int, int, int, int]] = []
        for x0, x1 in _row_runs(mask[y], gap):
            key = next_key
            next_key += 1
            parent[key] = key
            for _py, px0, px1, pkey in active:
                overlap = min(x1, px1) - max(x0, px0)
                if overlap > 0.3 * min(x1 - x0, px1 - px0):
                    union(pkey, key)
            fresh.append((y, x0, x1, key))
            items.append((y, x0, x1, key))
        active.extend(fresh)

    boxes: dict[int, list[int]] = {}
    for y, x0, x1, key in items:
        root = find(key)
        box = boxes.setdefault(root, [x0, y, x1, y + 1])
        box[0] = min(box[0], x0)
        box[1] = min(box[1], y)
        box[2] = max(box[2], x1)
        box[3] = max(box[3], y + 1)
    return [tuple(box) for box in boxes.values()]  # type: ignore[misc]


def _bands(
    mask: np.ndarray,
    *,
    min_height: int = 4,
    max_height: int = 90,
    split_ratio: float = 1.5,
) -> list[_Band]:
    """Group ink blobs into lines, splitting lines where panes are far apart."""
    blobs = [
        box
        for box in ink_blobs(mask)
        if min_height <= box[3] - box[1] <= max_height and box[2] - box[0] >= 2
    ]
    if not blobs:
        return []

    heights = [box[3] - box[1] for box in blobs]
    tolerance = max(3.0, 0.5 * float(np.median(heights)))

    rows: list[list[tuple[int, int, int, int]]] = []
    row_centres: list[float] = []
    for box in sorted(blobs, key=lambda b: ((b[1] + b[3]) / 2, b[0])):
        centre = (box[1] + box[3]) / 2
        for index, row_centre in enumerate(row_centres):
            if abs(row_centre - centre) <= tolerance:
                rows[index].append(box)
                row_centres[index] = sum((b[1] + b[3]) / 2 for b in rows[index]) / len(rows[index])
                break
        else:
            rows.append([box])
            row_centres.append(centre)

    bands: list[_Band] = []
    for row in rows:
        row.sort(key=lambda b: b[0])
        y0 = min(b[1] for b in row)
        y1 = max(b[3] for b in row)
        limit = max(split_ratio * (y1 - y0), 12)
        group = [row[0]]
        for box in row[1:]:
            if box[0] - group[-1][2] > limit:
                bands.append(
                    _Band(y0, y1, min(b[0] for b in group), max(b[2] for b in group))
                )
                group = [box]
            else:
                group.append(box)
        bands.append(_Band(y0, y1, min(b[0] for b in group), max(b[2] for b in group)))
    return bands


def column_panes(mask: np.ndarray, *, min_width: int | None = None) -> list[tuple[int, int]]:
    """Split the screen into vertical strips separated by empty columns.

    A sidebar and an editor share every row, so without this their text would
    be merged into one meaningless band. Panes are separated by column runs
    that contain no ink at all, which a real UI always leaves between panes.
    """
    height, width = mask.shape
    gap_min = min_width if min_width is not None else max(12, int(width * 0.012))
    columns = mask.sum(axis=0) > 0

    gaps: list[tuple[int, int]] = []
    x = 0
    while x < width:
        if columns[x]:
            x += 1
            continue
        end = x
        while end < width and not columns[end]:
            end += 1
        if end - x >= gap_min:
            gaps.append((x, end))
        x = end

    panes: list[tuple[int, int]] = []
    left = 0
    for gap_start, gap_end in gaps:
        if gap_start - left >= 4:
            panes.append((left, gap_start))
        left = gap_end
    if width - left >= 4:
        panes.append((left, width))
    return panes


def text_blocks(image: np.ndarray) -> list[_Block]:
    """Candidate multi-line text areas, best first."""
    mask = text_mask(image)
    blocks: list[_Block] = []
    for pane_x0, pane_x1 in column_panes(mask):
        pane = mask[:, pane_x0:pane_x1]
        for band in _bands(pane):
            band.x0 += pane_x0
            band.x1 += pane_x0
            for block in blocks:
                if block.can_absorb(band):
                    block.add(band)
                    break
            else:
                blocks.append(_Block([band]))
    blocks = [block for block in blocks if block.rows >= 3]
    blocks.sort(key=lambda block: block.score, reverse=True)
    return blocks


def _gutter_in_crop(image: np.ndarray, block: _Block, ocr: BaseOcr) -> bool:
    """OCR the block's left column and look for consecutive line numbers.

    The gutter is isolated by the empty column gap that separates it from the
    code, so a merged "20 del users" box cannot hide the numbers.
    """
    pad = 4
    x0 = max(0, block.x0 - pad)
    y0 = max(0, block.y0 - pad)
    x1 = min(image.shape[1], block.x1 + pad)
    y1 = min(image.shape[0], block.y1 + pad)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return False
    crop = image[y0:y1, x0:x1]
    mask = text_mask(crop)

    gap = find_column_gap(mask, max_x=max(12, int(crop.shape[1] * 0.45)), min_width=4)
    if gap is not None:
        # A number column needs code beside it: a block that is nothing but
        # line numbers (a narrow gutter mistaken for a pane) is not an editor.
        if mask[:, gap[1] :].sum() < mask[:, : gap[1]].sum():
            log.debug("block %s is only a number column, not an editor", (block.x0, block.y0))
            return False
    strip = crop if gap is None else crop[:, : gap[1]]
    if strip.shape[1] < 8:
        return False

    # Small code text reads much better upscaled; keep the aspect ratio.
    scale = max(1, min(3, int(round(300 / max(1, strip.shape[0])))))
    if scale > 1:
        strip = _resize(strip, scale)
    try:
        numbers = read_numbers(group_rows(ocr.read(strip)), scale=scale)
    except Exception as exc:  # pragma: no cover - backend specific
        log.debug("gutter check failed: %s", exc)
        return False
    return len(numbers) >= 2


def _resize(image: np.ndarray, scale: int) -> np.ndarray:
    from PIL import Image

    height, width = image.shape[:2]
    resized = Image.fromarray(image).resize((width * scale, height * scale), Image.LANCZOS)
    return np.asarray(resized, dtype=np.uint8)


def detect_editor_region(
    image: np.ndarray,
    *,
    ocr: BaseOcr | None = None,
    padding: int = 6,
    require_gutter: bool = False,
) -> Region | None:
    """Best guess at the editor rectangle, or None when no editor is on screen.

    With ``require_gutter`` only a block confirmed by a line-number gutter is
    accepted: a title card, a slide or a webcam is then reported as *no editor*
    instead of being mistaken for one. The caller can skip such frames and keep
    looking, which is what happens before the coding window appears in a video.
    """
    blocks = text_blocks(image)
    if not blocks:
        return None
    log.debug(
        "text blocks: %s",
        ", ".join(f"{b.x0},{b.y0} {b.x1 - b.x0}x{b.y1 - b.y0} rows={b.rows}" for b in blocks[:5]),
    )

    chosen = None
    fallback = None
    for block in blocks[:4]:
        region = _to_region(block, image.shape, padding)
        if fallback is None:
            fallback = region
        if ocr is None:
            chosen = region
            break
        if _gutter_in_crop(image, block, ocr):
            region.has_gutter = True
            chosen = region
            break

    if chosen is None:
        if require_gutter:
            if fallback is not None:
                log.debug(
                    "largest text area %s has no line-number gutter; not an editor",
                    fallback,
                )
            return None
        chosen = fallback
        if chosen is not None:
            log.warning(
                "no line-number gutter found; using the largest text area (%s). "
                "Pass --region x,y,w,h if that is not the editor.",
                chosen,
            )
    return chosen


def _to_region(block: _Block, shape, padding: int) -> Region:
    """Text bbox -> pane-sized rectangle.

    A text bbox shrinks to whatever is on screen right now, so it must be
    padded generously: code scrolled in later, or a longer line, has to stay
    inside the region.
    """
    height, width = shape[:2]
    line = max(float(block.pitch or 0), float(block.bands[0].height), 8.0)
    pad_left = max(padding, int(2 * line))
    pad_right = max(padding, int(4 * line))
    pad_y = max(padding, int(1.2 * line))
    x0 = max(0, block.x0 - pad_left)
    y0 = max(0, block.y0 - pad_y)
    x1 = min(width, block.x1 + pad_right)
    y1 = min(height, block.y1 + pad_y)
    return Region(
        x=x0,
        y=y0,
        w=max(1, x1 - x0),
        h=max(1, y1 - y0),
        rows=block.rows,
        pitch=block.pitch,
    )


def overlay_share(image: np.ndarray, *, delta: float = 45.0, min_row: float = 0.30) -> float:
    """Fraction of the crop covered by a flat panel that is not the editor.

    A hover hint, an autocomplete list, a context menu or a chat bubble is a
    large rectangle of one colour lying on top of the code. Its pixels differ
    sharply from the editor background and they fill whole rows, so the rows
    and columns that are mostly "some other colour" outline the panel.

    The flatness test is what keeps real code out: on a row of code most
    pixels are still the background colour, so the panel median lands on the
    background and the frame is not reported as covered.
    """
    gray = _gray(image)
    if gray.size == 0 or min(gray.shape) < 8:
        return 0.0
    counts = np.bincount(gray.astype(np.uint8).ravel(), minlength=256)
    background = float(np.argmax(counts))
    diff = np.abs(gray - background) > delta
    rows = diff.mean(axis=1) > min_row
    if rows.sum() < 3:
        return 0.0
    cols = diff[rows].mean(axis=0) > min_row
    if cols.sum() < 3:
        return 0.0
    panel = gray[np.ix_(rows, cols)]
    middle = float(np.median(panel))
    if abs(middle - background) < delta:
        return 0.0
    if float((np.abs(panel - middle) < delta).mean()) < 0.55:
        return 0.0
    return float(rows.sum() * cols.sum()) / float(gray.shape[0] * gray.shape[1])


def has_popup(image: np.ndarray, *, share: float = 0.15) -> bool:
    """True when a popup covers enough of the editor to spoil a read."""
    return overlay_share(image) >= share


def region_from_fractions(values, width: int, height: int) -> tuple[int, int, int, int]:
    """0..1 fractions -> pixel rectangle inside a ``width``x``height`` frame."""
    fx, fy, fw, fh = values
    x = int(round(fx * width))
    y = int(round(fy * height))
    w = int(round(fw * width))
    h = int(round(fh * height))
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return x, y, w, h


__all__ = [
    "Region",
    "detect_editor_region",
    "has_popup",
    "overlay_share",
    "region_from_fractions",
    "text_blocks",
    "text_mask",
]

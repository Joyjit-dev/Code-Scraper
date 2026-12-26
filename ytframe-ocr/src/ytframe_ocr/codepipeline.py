"""Code mode: rebuild a source file from the editor shown in a video.

The watch loop is shared with caption mode; everything code-specific lives in
:class:`CodeSink`:

1. find the editor pane (or use ``--region``),
2. split off the line-number gutter and OCR the code column on its own,
3. rebuild each line on a character grid so indentation survives,
4. vote every line across all frames, then rewrite the local file atomically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

import numpy as np

from .codecapture import (
    CodeBundle,
    CodeDocument,
    CodeFileWriter,
    Part,
    align_offset,
    opening_lines,
)
from .codeclean import clean_text, junk_count, similarity
from .coderepair import repair_code
from .codelayout import (
    assemble_row,
    estimate_char_width,
    find_column_gap,
    group_rows,
    read_numbers,
)
from .coderegion import (
    Region,
    detect_editor_region,
    has_popup,
    region_from_fractions,
    text_mask,
)
from .ocr import PreprocessOptions, create_engine
from .ocr.base import BaseOcr
from .pipeline import PipelineConfig, RunStats, save_frame, watch
from .reader import Frame
from .source import StreamSource
from .util import log

LINE_NUMBER_MODES = ("auto", "off")


@dataclass
class CodeConfig(PipelineConfig):
    # One numbered file per editor tab (the default), or a single file when
    # ``output`` is given.
    output: Path | None = None
    out_dir: Path = Path("captured_code")
    ext: str = "auto"
    clean: bool = True
    repair: bool = True
    numbered: bool = True

    # leave out frames where a hover hint, an autocomplete list or a menu lies
    # on top of the code: their text is not the code
    ignore_popups: bool = True

    # where the editor is: pixels in the processed frame, or fractions of it
    region: tuple[int, int, int, int] | None = None
    region_frac: tuple[float, float, float, float] | None = None

    # reconstruction
    line_numbers: str = "auto"
    decay: float = 0.6
    min_line_confidence: float = 0.0
    gutter_upscale: float = 3.0

    # print one analysed frame and stop, to tune --region quickly
    probe: bool = False


@dataclass
class CodeStats(RunStats):
    lines: int = 0
    rewrites: int = 0
    region: str = ""
    skipped: int = 0
    files: int = 0
    junk_lines: int = 0
    popups: int = 0


@dataclass
class Analysis:
    """What one frame contributed."""

    lines: list[tuple[int, str, float]] = field(default_factory=list)
    gutter: int = 0
    char_width: float = 0.0
    gutter_numbers: int = 0


def _upscale(image: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-6:
        return image
    from PIL import Image

    height, width = image.shape[:2]
    resized = Image.fromarray(image).resize(
        (max(1, int(width * scale)), max(1, int(height * scale))), Image.LANCZOS
    )
    return np.asarray(resized, dtype=np.uint8)


class CodeSink:
    """Keeps one :class:`CodeDocument` in sync with the editor on screen."""

    name = "code"
    REDETECT_EVERY = 12

    def __init__(self, cfg: CodeConfig, stats: CodeStats):
        self.cfg = cfg
        self.stats = stats
        self.engine: BaseOcr = create_engine(cfg.ocr, lang=cfg.lang)
        self.doc = CodeDocument(decay=cfg.decay, min_confidence=cfg.min_line_confidence)
        self.bundle: CodeBundle | None = None
        self.writer: CodeFileWriter | None = None
        if cfg.output is not None:
            self.writer = CodeFileWriter(Path(cfg.output))
        else:
            self.bundle = CodeBundle(
                Path(cfg.out_dir),
                ext=cfg.ext,
                clean=cfg.clean,
                repair=cfg.repair,
                numbered=cfg.numbered,
                decay=cfg.decay,
                min_confidence=cfg.min_line_confidence,
            )
        self.current: Part | None = None
        self._pending: list[Analysis] = []
        self.preprocess = PreprocessOptions(mode=cfg.preprocess, upscale=1.0)

        region = cfg.region
        if region is None and cfg.region_frac is not None:
            region = region_from_fractions(cfg.region_frac, cfg.width, cfg.height)
        self.region: Region | None = Region(*region) if region else None
        self.region_auto = region is None
        self._gutter_x: int | None = None  # None = not decided yet
        self._gutter_misses = 0
        self._probed = False
        self._seen = 0

    # -- description --------------------------------------------------------
    def describe(self) -> str:
        where = f"--region {self.region}" if self.region else "region: auto-detect"
        dest = self.writer.path if self.writer else self.cfg.out_dir
        return (
            f"code mode: OCR {self.engine.name} | every {self.cfg.interval:.2f}s | "
            f"{self.cfg.width}x{self.cfg.height} | {where} | "
            f"writing {dest}"
        )

    # -- per frame ----------------------------------------------------------
    def on_frame(self, frame: Frame, source: StreamSource) -> bool:
        image = frame.image
        if self.region is None:
            detected = self._detect(image)
            if detected is None:
                # An intro, a title card, a slide: no editor is on screen yet, so
                # there is nothing to read. Keep watching and start when it appears.
                self._skip(frame, "no editor pane on screen yet")
                return True
            self.region = detected
            self.stats.region = str(detected)
            log.info(
                "editor region: --region %s (%d text rows%s)",
                detected,
                detected.rows,
                ", line numbers detected" if detected.has_gutter else "",
            )

        self._seen += 1
        if self.region_auto and self._seen % self.REDETECT_EVERY == 0:
            self._grow_region(image)

        x, y, w, h = self.region.crop
        crop = image[y : y + h, x : x + w]
        if self.cfg.ignore_popups and has_popup(crop):
            self.stats.popups += 1
            self._skip(frame, "a popup covers the code (hover hint, autocomplete or menu)")
            if self.cfg.probe:
                self._report_probe(Analysis())
                return False
            return True
        analysis = self._analyse(crop)
        # A pinned region means the user told us where the editor is; only the
        # auto-detected region needs to prove, frame by frame, that it still is one.
        if analysis.lines and (not self.region_auto or self._looks_like_code(analysis)):
            self.stats.frames_with_text += 1
            self._route(analysis)
            self._publish(frame)
        else:
            self._skip(frame, "no code in the editor area")

        if self.cfg.probe:
            self._report_probe(analysis)
            return False
        return True

    def _observe(self, analysis: Analysis) -> None:
        for number, text, confidence in analysis.lines:
            if confidence >= self.cfg.min_confidence:
                self.doc.observe(number, text, confidence)

    def _opening(self, analysis: Analysis) -> list[str]:
        """First three lines when the editor starts at line 1, else nothing."""
        return opening_lines(self._numbered(analysis))

    @staticmethod
    def _numbered(analysis: Analysis) -> list[tuple[int, str]]:
        return [(number, text) for number, text, _ in analysis.lines]

    def _conflicts(self, opening: list[str]) -> bool:
        """Is this a different file from the one on screen a moment ago?"""
        if not opening or len(self.doc.lines) < 2:
            return False
        known = self.doc.render().splitlines()[:3]
        return similarity(" ".join(opening), " ".join(known)) < 0.6

    def _jumped(self, analysis: Analysis) -> bool:
        """Did the editor jump to line numbers this file does not have?

        Opening a scrolled library file (Ctrl+click on ``Stack``, say) leaves the
        gutter at 64 instead of restarting at 1, so the opening-line check sees
        nothing. A large gap means a different document is on screen.
        """
        if not analysis.lines or not self.doc.lines or self.bundle is None:
            return False
        numbers = [number for number, _, _ in analysis.lines]
        gap = self.bundle.JUMP
        return min(numbers) > max(self.doc.lines) + gap or max(numbers) < min(
            self.doc.lines
        ) - gap

    def _route(self, analysis: Analysis) -> None:
        """Send the frame to the right file; start a new one when the tab changes.

        A new tab restarts the gutter at 1 with different text. Two frames in a
        row must agree before a new file is opened, and those held-back frames
        are then replayed into it, so a single garbled read never splits a file.
        """
        if self.bundle is None:
            self._observe(analysis)
            return

        opening = self._opening(analysis)
        if self.current is None:
            self._bind(self.bundle.find_or_add(self._numbered(analysis)))
            self._pending.clear()
            self._observe(analysis)
            return
        if self._conflicts(opening) or self._jumped(analysis):
            self._pending.append(analysis)
            if len(self._pending) >= 2:
                pending, self._pending = self._pending, []
                part = self.bundle.find_or_add(self._numbered(pending[-1]))
                self._bind(part)
                for held in pending:
                    self._observe(held)
            return
        self._pending.clear()
        self._observe(analysis)

    def _bind(self, part: Part) -> None:
        """Make ``part`` the document being written to."""
        if self.current is part:
            return
        self.current = part
        self.doc = part.doc
        if part.number > 1 or part.path is not None:
            log.info("new file on screen: writing it as file %03d", part.number)

    def _detect(self, image: np.ndarray) -> Region | None:
        """Find the editor, insisting on a line-number gutter when auto-detecting.

        ``--line-numbers off`` says the editor has no gutter to find, so the
        softer (largest text area) detection is kept for that case.
        """
        require = self.region_auto and self.cfg.line_numbers != "off"
        return detect_editor_region(image, ocr=self.engine, require_gutter=require)

    def _looks_like_code(self, analysis: Analysis) -> bool:
        """Does this frame still show the editor, or did the video cut away?

        A code frame either comes with readable line numbers or with at least a
        few text rows. One or two stray lines (a title, a caption) are not code,
        and storing them would invent source lines.
        """
        if not analysis.lines:
            return False
        if analysis.gutter_numbers >= 2:
            return True
        return len(analysis.lines) >= 3

    def _skip(self, frame: Frame, reason: str) -> None:
        """Report a frame that contributed nothing, without flooding the log."""
        self.stats.skipped += 1
        if self.stats.skipped == 1:
            log.info(
                "%s (frame %d): skipping frames like this; capture starts when code "
                "is on screen. Pass --region x,y,w,h if your editor has no visible "
                "line numbers.",
                reason,
                frame.index,
            )
        elif self.stats.skipped % 30 == 0:
            log.info(
                "%d frame(s) skipped so far - still no code on screen (frame %d)",
                self.stats.skipped,
                frame.index,
            )
        else:
            log.debug("frame %d: %s", frame.index, reason)

    def _grow_region(self, image: np.ndarray) -> None:
        """Union in a fresh detection, so lines that appear later stay in view."""
        detected = self._detect(image)
        if detected is None or self.region is None:
            return
        current = self.region
        x0 = min(current.x, detected.x)
        y0 = min(current.y, detected.y)
        x1 = max(current.x + current.w, detected.x + detected.w)
        y1 = max(current.y + current.h, detected.y + detected.h)
        if (x0, y0, x1, y1) == (current.x, current.y, current.x + current.w, current.y + current.h):
            return
        # Only a block that really overlaps the editor may enlarge it. Without
        # this check a chat panel or a second window beside the editor is
        # unioned in, and its text is then read as code.
        if _overlap(current, detected) < 0.5 * min(
            current.w * current.h, detected.w * detected.h
        ):
            log.debug("not growing the region: %s is another pane", detected)
            return
        self.region = Region(x0, y0, x1 - x0, y1 - y0, rows=max(current.rows, detected.rows))
        self.stats.region = str(self.region)
        log.info("editor region grown to --region %s (more code on screen)", self.region)

    def _analyse(self, crop: np.ndarray) -> Analysis:
        gutter = self._resolve_gutter(crop)
        read_numbers = gutter and self.cfg.line_numbers != "off"
        numbers = self._read_gutter(crop[:, :gutter]) if read_numbers else []
        if read_numbers and not numbers:
            # One unreadable frame must not throw the gutter away for good; only
            # give up on it when several frames in a row have no numbers.
            self._gutter_misses += 1
            if self._gutter_misses >= 3:
                log.debug("left column has no line numbers; treating it as code")
                self._gutter_x = 0
                gutter, numbers = 0, []
        else:
            self._gutter_misses = 0

        code = crop[:, gutter:]
        rows = [
            row
            for row in group_rows(self.engine.read(self._prep(code, self.cfg.upscale)))
            if row.lines
        ]
        if not rows:
            return Analysis(gutter=gutter, gutter_numbers=len(numbers))

        char_w = estimate_char_width(rows)
        texts = [assemble_row(row.lines, char_w=char_w, snap_indent=4) for row in rows]
        confs = [row.confidence for row in rows]
        ys = [row.y / max(self.cfg.upscale, 1e-6) for row in rows]

        mapped = self._map_rows_to_numbers(ys, numbers) if numbers else None
        if mapped is None and numbers:
            # The gutter was readable but its numbers did not line up with the
            # code rows: part of the code column is hidden. Guessing positions
            # here is what appends a second copy of the whole file, so this
            # frame is left out instead.
            log.debug("gutter numbers do not line up with the code rows")
            return Analysis(gutter=gutter, gutter_numbers=len(numbers))
        if mapped is not None:
            # Rows the gutter did not match are left out, not guessed: a blank
            # line has no text row, and inventing one would shift every line
            # below it.
            lines = [(mapped[index], texts[index], confs[index]) for index in sorted(mapped)]
        else:
            numbers_for_rows = self._sequential(ys, texts)
            lines = [
                (numbers_for_rows[index], texts[index], confs[index])
                for index in range(len(rows))
            ]
        return Analysis(
            lines=lines, gutter=gutter, char_width=char_w, gutter_numbers=len(numbers)
        )

    def _resolve_gutter(self, crop: np.ndarray) -> int:
        """Width of the line-number column, found by its empty gap.

        The gutter is dropped even with ``--line-numbers off`` (there the
        numbers just are not used for positioning), so the code is never
        contaminated by them.
        """
        if self._gutter_x is not None:
            return self._gutter_x
        gap = find_column_gap(text_mask(crop), max_x=int(crop.shape[1] * 0.35))
        self._gutter_x = gap[1] if gap else 0
        log.debug("gutter width: %dpx (gap %s)", self._gutter_x, gap)
        return self._gutter_x

    def _read_gutter(self, strip: np.ndarray) -> list[tuple[float, int]]:
        if strip.size == 0:
            return []
        scale = self.cfg.gutter_upscale
        numbers = read_numbers(
            group_rows(self.engine.read(self._prep(strip, scale))), scale=scale
        )
        return numbers

    def _map_rows_to_numbers(
        self, ys: list[float], numbers: list[tuple[float, int]]
    ) -> dict[int, int] | None:
        """Match each visible code row to the gutter number beside it."""
        if not numbers:
            return None
        pitch = median([b[0] - a[0] for a, b in zip(numbers, numbers[1:])]) if len(numbers) > 1 else 20.0
        tolerance = max(4.0, 0.5 * pitch)
        mapping: dict[int, int] = {}
        for index, y in enumerate(ys):
            nearest_y, nearest_n = min(numbers, key=lambda item: abs(item[0] - y))
            if abs(nearest_y - y) <= tolerance:
                mapping[index] = nearest_n
        if len(mapping) < max(1, len(ys) * 0.5):
            return None
        return mapping

    def _sequential(self, ys: list[float], texts: list[str]) -> dict[int, int]:
        """No gutter: place the visible block by matching what we already know."""
        start = align_offset(texts, self.doc.rendered_lines)
        if self._gutter_x is None:
            self._gutter_x = 0
        return {index: start + index for index in range(len(texts))}

    def _prep(self, image: np.ndarray, scale: float) -> np.ndarray:
        processed = self.preprocess.apply(image) if self.cfg.preprocess != "none" else image
        return _upscale(processed, scale)

    # -- output -------------------------------------------------------------
    def _publish(self, frame: Frame) -> None:
        before = self.stats.lines
        text = self.doc.render()
        self.stats.lines = len(text.splitlines())
        path = self._write(text)
        if path is not None:
            self.stats.rewrites += 1
            log.info(
                "updated %s: %d lines (%+d in this frame)",
                path.name,
                self.stats.lines,
                self.stats.lines - before,
            )
            if self.cfg.save_frames:
                save_frame(self.cfg.save_frames, frame)
        else:
            self.stats.duplicates += 1
        self.stats.entries = self.stats.lines

    def _write(self, text: str) -> Path | None:
        """Write the current document. Returns the path, or None if unchanged."""
        if self.bundle is not None:
            if self.current is None:
                return None
            self.stats.junk_lines = junk_count(text)
            return self.bundle.write(self.current, text)
        if self.writer is None:  # pragma: no cover - one of the two is always set
            return None
        self.stats.junk_lines = junk_count(text)
        body = clean_text(text) if self.cfg.clean else text
        if self.cfg.repair:
            body, _ = repair_code(body)
        return self.writer.path if self.writer.write(body) else None

    def _report_probe(self, analysis: Analysis) -> None:
        log.info("region: --region %s", self.region)
        log.info(
            "gutter: %dpx | char width: %.1fpx | %d lines read",
            analysis.gutter,
            analysis.char_width,
            len(analysis.lines),
        )
        for number, text, confidence in analysis.lines:
            log.info("  %4d  %.2f  %r", number, confidence, text)
        log.info("--- reconstructed ---\n%s", self.doc.render())

    def finish(self) -> None:
        if self.bundle is not None:
            self.bundle.write_all()
            self.stats.files = len(self.bundle.paths())
            return
        if self.doc.lines:
            self._write(self.doc.render())

    def summary(self, stats: RunStats) -> str:
        info = self.doc.summary()
        if info["unseen"]:
            log.warning(
                "%d line(s) were never read and are blank in the file; "
                "lower --min-confidence or raise --upscale",
                info["unseen"],
            )
        weak = self.doc.uncertain_lines()
        if weak:
            preview = ", ".join(str(n) for n in weak[:12])
            more = "..." if len(weak) > 12 else ""
            log.warning(
                "%d line(s) had disagreeing OCR reads - check %s%s in %s",
                len(weak),
                preview,
                more,
                self.writer.path.name,
            )
        skipped = f", {self.stats.skipped} frames skipped" if self.stats.skipped else ""
        if self.bundle is not None:
            target = str(self.cfg.out_dir)
            files = f" in {len(self.bundle.paths())} file(s)"
        else:
            target = str(self.writer.path if self.writer else self.cfg.out_dir)
            files = ""
        return (
            f"done: {stats.frames} frames, {info['lines']} code lines "
            f"({info['confident_lines']} high confidence), "
            f"{self.stats.rewrites} file updates{files}, {stats.runtime:.0f}s elapsed -> "
            f"{target}{skipped}"
        )


def _overlap(a: Region, b: Region) -> int:
    """Area two rectangles share, in pixels."""
    width = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
    height = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
    return max(0, width) * max(0, height)


def run_code(cfg: CodeConfig) -> CodeStats:
    stats = CodeStats(output=Path(cfg.output) if cfg.output else Path(cfg.out_dir))
    return watch(cfg, CodeSink(cfg, stats), stats)


__all__ = ["Analysis", "CodeBundle", "CodeConfig", "CodeSink", "CodeStats", "Part", "run_code"]

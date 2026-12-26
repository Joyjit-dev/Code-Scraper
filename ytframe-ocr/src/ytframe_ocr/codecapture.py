"""Rebuild a source file from thousands of partial reads of the same lines.

A tutorial leaves each line of code on screen for many seconds, so the same
line is OCR'd over and over. Voting character-by-character over those reads
cancels most OCR noise: the wrong glyph rarely wins twice at the same column.
Recent reads are weighted more heavily (``decay``) so that a line being typed
settles on its final text instead of averaging over every intermediate state.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from .codeclean import clean_text, file_name, similarity
from .coderepair import repair_code
from .util import log


def tidy_spacing(text: str) -> str:
    """Drop a stray space before a closing bracket - outside strings/comments.

    The OCR model often inserts a space before ``)`` (``print(users )``). Inside
    a string literal the same space could be part of the data, so quotes and
    comments are skipped.
    """
    out: list[str] = []
    quote: str | None = None
    index = 0
    while index < len(text):
        char = text[index]
        if quote:
            out.append(char)
            if char == "\\" and index + 1 < len(text):
                out.append(text[index + 1])
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if char in "\"'":
            quote = char
            out.append(char)
            index += 1
            continue
        if char == "#":
            out.append(text[index:])
            break
        if char == " " and index + 1 < len(text) and text[index + 1] in ")]}":
            index += 1
            continue
        out.append(char)
        index += 1
    return "".join(out)


@dataclass
class LineState:
    """Weighted votes for one source line.

    Two tallies are kept: whole-line readings and per-column characters. A
    single clean reading of the complete line is the most trustworthy thing
    OCR gives us, so it wins when one reading dominates; column votes are the
    fallback when every read is slightly different (or the line was only ever
    seen partly).
    """

    columns: list[dict[str, float]] = field(default_factory=list)
    readings: dict[str, float] = field(default_factory=dict)
    observations: int = 0
    best_confidence: float = 0.0
    last_confidence: float = 0.0

    def observe(self, text: str, confidence: float, decay: float) -> None:
        cleaned = text.rstrip()
        if decay < 1.0 and self.readings:
            for key in list(self.readings):
                self.readings[key] *= decay
                if self.readings[key] < 0.02:
                    del self.readings[key]
        self.readings[cleaned] = self.readings.get(cleaned, 0.0) + max(0.05, confidence)
        while len(self.columns) < len(text):
            self.columns.append({})
        for index, char in enumerate(text):
            cell = self.columns[index]
            if decay < 1.0 and cell:
                for key in list(cell):
                    cell[key] *= decay
                    if cell[key] < 0.02:
                        del cell[key]
            # Spaces vote too: otherwise a column that is empty in most reads
            # and holds one stray glyph in a few reads renders that glyph.
            cell[char] = cell.get(char, 0.0) + max(0.05, confidence)
        self.observations += 1
        self.best_confidence = max(self.best_confidence, confidence)
        self.last_confidence = confidence

    @property
    def unanimity(self) -> float:
        """Average agreement of the winning character across columns."""
        scores: list[float] = []
        for cell in self.columns:
            total = sum(cell.values())
            if total <= 0:
                continue
            scores.append(max(cell.values()) / total)
        return sum(scores) / len(scores) if scores else 1.0

    def render(self, *, min_share: float = 0.4, reading_share: float = 0.45) -> str:
        if self.readings:
            text, weight = max(self.readings.items(), key=lambda item: item[1])
            total = sum(self.readings.values())
            if total > 0 and weight >= reading_share * total:
                return tidy_spacing(text)

        chars: list[str] = []
        for cell in self.columns:
            if not cell:
                chars.append(" ")
                continue
            total = sum(cell.values())
            char, weight = max(cell.items(), key=lambda item: item[1])
            # A column whose winner has faded below ``min_share`` of the vote
            # is a character that was deleted on screen (backspace), not text.
            chars.append(" " if total <= 0 or weight < min_share * total else char)
        return tidy_spacing("".join(chars).rstrip())


class CodeDocument:
    """Absolute line number -> line state, rendered back into one file body."""

    def __init__(self, *, decay: float = 0.6, min_confidence: float = 0.0):
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay must be in (0, 1]")
        self.decay = decay
        self.min_confidence = min_confidence
        self.lines: dict[int, LineState] = {}
        self.first_line: int | None = None
        self.unseen: set[int] = set()

    # -- updates ------------------------------------------------------------
    def observe(self, line_no: int, text: str, confidence: float = 1.0) -> bool:
        """Record one reading of ``line_no``. Returns True if it was accepted."""
        if line_no < 1:
            return False
        if confidence < self.min_confidence:
            return False
        state = self.lines.setdefault(line_no, LineState())
        state.observe(text, confidence, self.decay)
        if self.first_line is None or line_no < self.first_line:
            self.first_line = line_no
        self.unseen.discard(line_no)
        return True

    # -- rendering ----------------------------------------------------------
    def render(self) -> str:
        if not self.lines:
            return ""
        low = self.first_line or min(self.lines)
        high = max(self.lines)
        self.unseen = {n for n in range(low, high + 1) if n not in self.lines}
        out: list[str] = []
        for number in range(low, high + 1):
            state = self.lines.get(number)
            out.append(state.render() if state else "")
        return "\n".join(out) + "\n"

    @property
    def rendered_lines(self) -> list[str]:
        return self.render().splitlines()

    def uncertain_lines(self, threshold: float = 0.75, min_observations: int = 2) -> list[int]:
        """Lines where the reads disagreed, i.e. worth a human look."""
        return sorted(
            number
            for number, state in self.lines.items()
            if state.observations >= min_observations and state.unanimity < threshold
        )

    def summary(self) -> dict:
        total = len(self.lines)
        confident = sum(
            1 for state in self.lines.values() if state.best_confidence >= 0.6
        )
        return {
            "lines": total,
            "confident_lines": confident,
            "first_line": self.first_line,
            "last_line": max(self.lines) if self.lines else None,
            "unseen": len(self.unseen),
            "uncertain": len(self.uncertain_lines()),
        }


def align_offset(visible: list[str], known: list[str]) -> int:
    """1-based line number where ``visible`` starts inside ``known``.

    Used only when no line-number gutter is available: find the offset whose
    overlap with the already-known document is largest, otherwise append.
    """
    if not known or not visible:
        return 1
    best_offset, best_score = len(known) + 1, 0.0
    for offset in range(1, len(known) + 2):
        score = 0.0
        compared = 0
        for index, text in enumerate(visible):
            target = offset - 1 + index
            if target >= len(known):
                break
            compared += 1
            if known[target].strip() == text.strip():
                score += 1.0
            else:
                score += SequenceMatcher(
                    None, known[target].strip(), text.strip(), autojunk=False
                ).ratio()
        if compared == 0:
            continue
        if score > best_score or (score == best_score and offset < best_offset):
            best_offset, best_score = offset, score
    # A block that matches nothing is new content: append after the document.
    if best_score < max(1.0, 0.5 * len(visible)):
        return len(known) + 1
    return best_offset


def atomic_write(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` through a temp file, never in place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="\n",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_name = handle.name
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except OSError as exc:
        if tmp_name and os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:  # pragma: no cover
                pass
        log.warning("could not write %s (%s); writing in place", path, exc)
        path.write_text(text, encoding="utf-8", newline="\n")


class CodeFileWriter:
    """Atomically rewrites one file whenever the reconstruction changes."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._last: str | None = None
        self.writes = 0

    def write(self, text: str) -> bool:
        if text == self._last:
            return False
        atomic_write(self.path, text)
        self._last = text
        self.writes += 1
        return True

    @property
    def last_text(self) -> str | None:
        return self._last


def opening_lines(lines: list[tuple[int, str]]) -> list[str]:
    """First three lines when the editor starts at line 1, else nothing."""
    by_number = {number: text for number, text in lines}
    if 1 not in by_number:
        return []
    return [by_number[number] for number in sorted(by_number) if number <= 3][:3]


@dataclass
class Part:
    """One file the tutorial showed: a document plus the file it is written to."""

    number: int
    doc: CodeDocument
    path: Path | None = None
    last_text: str | None = None
    reported: bool = False

    @property
    def opening(self) -> list[str]:
        return self.doc.render().splitlines()[:3]


class CodeBundle:
    """A numbered folder of source files, one per file the tutorial opened.

    Each editor tab is written as ``001_<name>.<ext>``, ``002_<name>.<ext>``, ...
    in the order the video showed them. The extension comes from the code itself
    and the name from the first function or class it defines, so the folder reads
    like a project instead of one long text dump.
    """

    MATCH = 0.6  # opening-line similarity that counts as "the same file again"
    JUMP = 25  # a jump this far in the line numbers means "another document"

    def __init__(
        self,
        directory: Path,
        *,
        ext: str = "auto",
        clean: bool = True,
        repair: bool = True,
        numbered: bool = True,
        decay: float = 0.6,
        min_confidence: float = 0.0,
    ):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.ext = ext
        self.clean = clean
        self.repair = repair
        self.numbered = numbered
        self.decay = decay
        self.min_confidence = min_confidence
        self.parts: dict[int, Part] = {}
        self.writes = 0

    # -- which file is on screen? -------------------------------------------
    def find_or_add(self, lines: list[tuple[int, str]]) -> Part:
        """The part this block of numbered lines belongs to, else a new one.

        A part is recognised two ways: its opening lines (the usual case, the
        editor restarts at line 1) and the text of any line numbers the part
        already knows. The second way matters when the presenter jumps into a
        library file that is already scrolled: the gutter starts at 64, so there
        is no opening, but the numbered lines are the same ones seen before.
        """
        opening = opening_lines(lines)
        wanted = " ".join(opening)
        by_number = dict(lines)
        best: Part | None = None
        best_score = 0.0
        for number in sorted(self.parts):
            part = self.parts[number]
            score = similarity(wanted, " ".join(part.opening)) if opening else 0.0
            shared = [n for n in by_number if n in part.doc.lines]
            if len(shared) >= 2:
                hits = sum(
                    1
                    for n in shared
                    if similarity(by_number[n], part.doc.lines[n].render()) >= 0.8
                )
                score = max(score, hits / len(shared))
            if score > best_score:
                best, best_score = part, score
        if best is not None and best_score >= self.MATCH:
            return best
        number = max(self.parts, default=0) + 1
        part = Part(number, CodeDocument(decay=self.decay, min_confidence=self.min_confidence))
        self.parts[number] = part
        return part

    # -- output -------------------------------------------------------------
    def write(self, part: Part, text: str) -> Path | None:
        """Rewrite this part's file. Returns the path, or None when unchanged."""
        body = clean_text(text) if self.clean else text
        if not body.strip():
            return None
        report = None
        if self.repair:
            body, report = repair_code(body, ext=self.ext)
            if not body.strip():
                return None
        if body == part.last_text and part.path is not None:
            return None
        path = self.directory / file_name(
            part.number, body, ext=self.ext, numbered=self.numbered
        )
        if report is not None and report.total() and not part.reported:
            part.reported = True
            log.info("repaired %s: %s put back", path.name, report.describe())
        if part.path is not None and part.path != path and part.path.exists():
            # The language or the name became clear only after more lines were
            # read (a Python file with no ``def`` yet): keep one file, not two.
            try:
                os.replace(part.path, path)
            except OSError:  # pragma: no cover
                pass
        atomic_write(path, body)
        part.path, part.last_text = path, body
        self.writes += 1
        return path

    def write_all(self) -> int:
        written = 0
        for number in sorted(self.parts):
            part = self.parts[number]
            if self.write(part, part.doc.render()) is not None:
                written += 1
        return written

    def paths(self) -> list[Path]:
        return [p.path for _, p in sorted(self.parts.items()) if p.path is not None]


__all__ = [
    "CodeBundle",
    "CodeDocument",
    "CodeFileWriter",
    "LineState",
    "Part",
    "align_offset",
    "atomic_write",
    "opening_lines",
    "tidy_spacing",
]

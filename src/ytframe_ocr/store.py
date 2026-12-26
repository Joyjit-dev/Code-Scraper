"""The "diff text file": append-only, one line per *new* on-screen text."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .textdiff import compare_key, normalize, same_text
from .util import log

TIMESTAMPED_RE = re.compile(r"^\[(?P<ts>[^\]]*)\]\s?(?P<text>.*)$")

FORMATS = ("timestamped", "plain", "jsonl")


@dataclass
class StoreConfig:
    path: Path
    fmt: str = "timestamped"
    min_chars: int = 2
    similarity: float = 0.85
    compare_window: int = 1

    def __post_init__(self) -> None:
        if self.fmt not in FORMATS:
            raise ValueError(f"fmt must be one of {FORMATS}")
        if self.compare_window < 1:
            raise ValueError("compare_window must be >= 1")
        if not 0.0 < self.similarity <= 1.0:
            raise ValueError("similarity must be in (0, 1]")


@dataclass
class OfferResult:
    written: bool
    reason: str = ""


class DiffTextStore:
    """Appends a new line only when the text differs from recent entries."""

    def __init__(self, config: StoreConfig):
        self.config = config
        self.path = Path(config.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._history: list[str] = self._load_history()
        self._fh = self.path.open("a", encoding="utf-8", newline="\n")

    # -- history so a restart never repeats the tail of the file -------------
    def _load_history(self) -> list[str]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return []
        texts: list[str] = []
        try:
            with self.path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    text = self._parse_line(line)
                    if text:
                        texts.append(text)
        except OSError as exc:  # pragma: no cover
            log.warning("could not read existing output %s: %s", self.path, exc)
            return []
        return texts[-self.config.compare_window:]

    def _parse_line(self, line: str) -> str:
        line = line.rstrip("\n")
        if not line.strip():
            return ""
        if self.config.fmt == "jsonl":
            try:
                return str(json.loads(line).get("text", ""))
            except (json.JSONDecodeError, AttributeError):
                return ""
        if self.config.fmt == "timestamped":
            match = TIMESTAMPED_RE.match(line)
            return match.group("text") if match else line
        return line

    # -- main API -----------------------------------------------------------
    def offer(
        self,
        text: str,
        *,
        timestamp: str,
        confidence: float = 1.0,
        media_time: float | None = None,
        source: str = "",
    ) -> OfferResult:
        """Write ``text`` unless it is too short or matches a recent entry."""
        cleaned = normalize(text)
        if len(compare_key(cleaned)) < max(1, self.config.min_chars):
            return OfferResult(False, "empty")

        for previous in self._history[-self.config.compare_window:]:
            if same_text(cleaned, previous, self.config.similarity):
                return OfferResult(False, "duplicate")

        entry: dict = {
            "time": timestamp,
            "text": cleaned,
            "confidence": round(float(confidence), 4),
        }
        if media_time is not None:
            entry["media_time"] = round(float(media_time), 3)
        if source:
            entry["source"] = source

        self._write(entry)
        self._remember(cleaned)
        return OfferResult(True)

    def _write(self, entry: dict) -> None:
        if self.config.fmt == "jsonl":
            line = json.dumps(entry, ensure_ascii=False)
        elif self.config.fmt == "plain":
            line = entry["text"]
        else:
            line = f"[{entry['time']}] {entry['text']}"
        self._fh.write(line + "\n")
        self._fh.flush()

    def _remember(self, text: str) -> None:
        self._history.append(text)
        keep = self.config.compare_window * 2 + 8
        if len(self._history) > keep:
            del self._history[:-keep]

    @property
    def history(self) -> list[str]:
        return list(self._history)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()

    def __enter__(self) -> "DiffTextStore":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

"""The watch loop shared by both modes, plus the caption/text pipeline.

``watch`` owns everything about *getting* frames: resolving the link, following a
live stream, reconnecting, noticing stalls and reporting ffmpeg failures. A sink
decides what to do with each frame, which is how code mode reuses all of it.
"""

from __future__ import annotations

import datetime as _dt
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from .ocr import PreprocessOptions, create_engine
from .reader import Frame, FrameReader, ReadOptions, StreamStalled
from .source import SourceError, StreamSource, describe, resolve_source
from .store import DiffTextStore, StoreConfig
from .textdiff import clean_lines
from .util import format_media_time, format_wall_time, log


@dataclass
class PipelineConfig:
    target: str
    output: Path = Path("on_screen_text.txt")

    # frame sampling
    interval: float = 2.0
    width: int = 1280
    height: int = 720
    crop: tuple[int, int, int, int] | None = None
    start: float = 0.0
    max_frames: int | None = None

    # OCR
    ocr: str = "auto"
    lang: str | None = None
    min_confidence: float = 0.35
    min_chars: int = 2
    preprocess: str = "none"
    upscale: float = 1.0

    # dedupe / output
    similarity: float = 0.85
    dedupe_window: int = 1
    out_format: str = "timestamped"

    # optional frame dump (only frames that produced a new line)
    save_frames: Path | None = None

    # stream handling
    format_selector: str | None = None
    cookies: str | None = None
    cookies_from_browser: str | None = None
    ffmpeg: str | None = None
    stall_timeout: float = 45.0
    reconnect_delay: float = 3.0
    max_reconnects: int = 100


@dataclass
class RunStats:
    frames: int = 0
    frames_with_text: int = 0
    entries: int = 0
    duplicates: int = 0
    started: _dt.datetime = field(default_factory=_dt.datetime.now)
    output: Path | None = None

    @property
    def runtime(self) -> float:
        return (_dt.datetime.now() - self.started).total_seconds()


class FrameSink(Protocol):
    """Per-frame handler: return False to stop watching."""

    name: str

    def describe(self) -> str: ...

    def on_frame(self, frame: Frame, source: StreamSource) -> bool: ...

    def finish(self) -> None: ...

    def summary(self, stats: RunStats) -> str: ...


def ocr_frame(
    engine, preprocess: PreprocessOptions, cfg: PipelineConfig, image: np.ndarray
) -> tuple[str, float]:
    lines = engine.read(preprocess.apply(image))
    kept = [ln for ln in lines if ln.confidence >= cfg.min_confidence]
    confidence = sum(ln.confidence for ln in kept) / len(kept) if kept else 0.0
    return clean_lines([ln.text for ln in kept]), confidence


def save_frame(directory: Path, frame: Frame) -> None:
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    name = f"frame_{frame.index:06d}_{format_media_time(frame.media_time).replace(':', '-')}.jpg"
    try:
        Image.fromarray(frame.image).save(directory / name, quality=88)
    except OSError as exc:
        log.warning("could not save frame %s: %s", name, exc)


class TextSink:
    """Caption/ticker mode: append only new on-screen text lines."""

    name = "text"

    def __init__(self, cfg: PipelineConfig, stats: RunStats):
        self.cfg = cfg
        self.stats = stats
        self.store = DiffTextStore(
            StoreConfig(
                path=Path(cfg.output),
                fmt=cfg.out_format,
                min_chars=cfg.min_chars,
                similarity=cfg.similarity,
                compare_window=cfg.dedupe_window,
            )
        )
        self.engine = create_engine(cfg.ocr, lang=cfg.lang)
        self.preprocess = PreprocessOptions(mode=cfg.preprocess, upscale=cfg.upscale)

    def describe(self) -> str:
        return (
            f"OCR engine: {self.engine.name} | every {self.cfg.interval:.2f}s | "
            f"{self.cfg.width}x{self.cfg.height} | writing {self.store.path} "
            f"({self.cfg.out_format})"
        )

    def on_frame(self, frame: Frame, source: StreamSource) -> bool:
        text, confidence = ocr_frame(self.engine, self.preprocess, self.cfg, frame.image)
        if not text:
            return True
        self.stats.frames_with_text += 1
        stamp = (
            format_wall_time(frame.wall_time) if source.is_live else format_media_time(frame.media_time)
        )
        result = self.store.offer(
            text,
            timestamp=stamp,
            confidence=confidence,
            media_time=None if source.is_live else frame.media_time,
            source=source.page_url,
        )
        if result.written:
            self.stats.entries += 1
            log.info("%s  +  %s", stamp, text)
            if self.cfg.save_frames:
                save_frame(self.cfg.save_frames, frame)
        elif result.reason == "duplicate":
            self.stats.duplicates += 1
            log.debug("%s  ~  unchanged", stamp)
        return True

    def finish(self) -> None:
        self.store.close()

    def summary(self, stats: RunStats) -> str:
        return (
            f"done: {stats.frames} frames, {stats.frames_with_text} frames with text, "
            f"{stats.entries} new lines, {stats.duplicates} skipped duplicates, "
            f"{stats.runtime:.0f}s elapsed -> {stats.output}"
        )


def watch(cfg: PipelineConfig, sink: FrameSink, stats: RunStats) -> RunStats:
    """Run until the video ends, ``max_frames`` is hit, or Ctrl+C."""
    read_opts = ReadOptions(
        interval=cfg.interval,
        width=cfg.width,
        height=cfg.height,
        crop=cfg.crop,
        start=cfg.start,
        ffmpeg=cfg.ffmpeg,
        stall_timeout=cfg.stall_timeout,
    )
    log.info(sink.describe())

    # One counter for every retry: a failed resolve after a stall counts too.
    attempts = 0
    try:
        while True:
            try:
                source = resolve_source(
                    cfg.target,
                    format_selector=cfg.format_selector,
                    cookies=cfg.cookies,
                    cookies_from_browser=cfg.cookies_from_browser,
                )
            except SourceError as exc:
                if attempts == 0:
                    raise
                if attempts >= cfg.max_reconnects:
                    log.error("giving up after %d reconnect attempts: %s", attempts, exc)
                    return stats
                attempts += 1
                log.warning(
                    "could not re-resolve (%s); retrying in %.0fs [%d/%d]",
                    exc,
                    cfg.reconnect_delay,
                    attempts,
                    cfg.max_reconnects,
                )
                time.sleep(max(0.0, cfg.reconnect_delay))
                continue

            if attempts == 0:
                log.info("source: %s", describe(source))
                if source.is_live and cfg.start:
                    log.warning("--start is ignored for live streams")
            else:
                log.info("reconnected: %s", describe(source))

            reader = FrameReader(source, read_opts)
            stalled = False
            stderr_tail = ""
            try:
                for frame in reader:
                    stats.frames += 1
                    if sink.on_frame(frame, source) is False:
                        return stats
                    if stats.frames % 30 == 0:
                        log.info(
                            "progress: %d frames, %d new lines, %d duplicates",
                            stats.frames,
                            stats.entries,
                            stats.duplicates,
                        )
                    if cfg.max_frames is not None and stats.frames >= cfg.max_frames:
                        log.info("reached --max-frames %d", cfg.max_frames)
                        return stats
            except StreamStalled as exc:
                stalled = True
                log.warning("stream stalled: %s", exc)
            except KeyboardInterrupt:
                log.info("interrupted by user")
                return stats
            finally:
                stderr_tail = reader.stderr_tail()
                reader.close()

            # A stall kills ffmpeg with a signal; anything else non-zero is a
            # real failure (403, geo block, broken stream) worth showing.
            failed = not stalled and reader.returncode not in (0, None)
            if failed:
                log.error(
                    "ffmpeg stopped with exit code %s%s",
                    reader.returncode,
                    f": {stderr_tail}" if stderr_tail else "",
                )

            if not source.is_live:
                if not stalled and not failed:
                    log.info("finished reading the video")
                return stats

            if attempts >= cfg.max_reconnects:
                log.error("giving up after %d reconnects", attempts)
                return stats
            attempts += 1
            log.info(
                "re-resolving live stream in %.0fs [%d/%d]",
                cfg.reconnect_delay,
                attempts,
                cfg.max_reconnects,
            )
            time.sleep(max(0.0, cfg.reconnect_delay))
    finally:
        sink.finish()
        log.info(sink.summary(stats))


def run(cfg: PipelineConfig) -> RunStats:
    """Caption mode: append new on-screen text to a diff file."""
    stats = RunStats(output=Path(cfg.output))
    return watch(cfg, TextSink(cfg, stats), stats)


__all__ = [
    "FrameSink",
    "PipelineConfig",
    "RunStats",
    "TextSink",
    "ocr_frame",
    "run",
    "save_frame",
    "watch",
]

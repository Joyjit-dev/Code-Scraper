"""Tiny shared helpers."""

from __future__ import annotations

import datetime as _dt
import logging

log = logging.getLogger("ytframe_ocr")


def format_media_time(seconds: float) -> str:
    """Seconds since the start of the video -> HH:MM:SS."""
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_wall_time(when: _dt.datetime | None = None) -> str:
    """Local wall-clock time -> HH:MM:SS (used for live streams)."""
    return (when or _dt.datetime.now()).strftime("%H:%M:%S")

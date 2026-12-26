"""ffmpeg discovery and filter construction."""

from __future__ import annotations

import os
import shutil

from .util import log


class FFmpegNotFound(RuntimeError):
    """No usable ffmpeg binary could be located."""


def find_ffmpeg(preferred: str | None = None) -> str:
    """Return a path to an ffmpeg executable.

    Lookup order: explicit ``--ffmpeg`` value, ``$FFMPEG_BINARY``, ``ffmpeg`` on
    PATH, then the static build shipped by the ``imageio-ffmpeg`` pip package
    (so users without a system ffmpeg still work).
    """
    candidates: list[str] = []
    if preferred:
        candidates.append(preferred)
    env = os.environ.get("FFMPEG_BINARY")
    if env:
        candidates.append(env)
    candidates.append("ffmpeg")

    for cand in candidates:
        found = shutil.which(cand)
        if found:
            return found
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand

    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            log.debug("using bundled ffmpeg from imageio-ffmpeg: %s", exe)
            return exe
    except Exception as exc:  # pragma: no cover - depends on host
        log.debug("imageio-ffmpeg unavailable: %s", exc)

    raise FFmpegNotFound(
        "ffmpeg was not found. Install it and put it on PATH "
        "(Windows: winget install Gyan.FFmpeg, macOS: brew install ffmpeg, "
        "Debian/Ubuntu: sudo apt install ffmpeg), or run "
        "`pip install imageio-ffmpeg` to get a bundled static build, or pass "
        "--ffmpeg /path/to/ffmpeg."
    )


def build_video_filter(
    width: int,
    height: int,
    crop: tuple[int, int, int, int] | None = None,
) -> str:
    """Filter chain that yields fixed-size RGB frames we can read from a pipe.

    Everything is letterboxed to ``width``x``height`` so frames have a constant
    byte size. ``crop`` is (x, y, w, h) in that letterboxed coordinate space and
    restricts OCR to the region that actually holds text (captions, tickers...).
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    chain = [
        f"scale={width}:{height}:force_original_aspect_ratio=decrease",
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black",
    ]
    if crop is not None:
        x, y, w, h = crop
        if w <= 0 or h <= 0:
            raise ValueError("crop width/height must be positive")
        if x < 0 or y < 0 or x + w > width or y + h > height:
            raise ValueError(
                f"crop {x},{y},{w},{h} does not fit inside {width}x{height}"
            )
        chain.append(f"crop={w}:{h}:{x}:{y}")
    return ",".join(chain)

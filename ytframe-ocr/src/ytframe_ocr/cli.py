"""Command line entry point: ``ytframe-ocr <url>``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__
from .ffmpeg import FFmpegNotFound
from .ocr import OcrUnavailable
from .pipeline import PipelineConfig, run
from .source import SourceError
from .store import FORMATS


def _crop(value: str) -> tuple[int, int, int, int]:
    parts = value.replace(" ", "").split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("crop must be x,y,w,h")
    try:
        x, y, w, h = (int(p) for p in parts)
    except ValueError:
        raise argparse.ArgumentTypeError("crop values must be integers") from None
    if min(x, y) < 0 or w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("crop needs x,y >= 0 and w,h > 0")
    return x, y, w, h


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ytframe-ocr",
        description=(
            "Watch a YouTube video or live stream locally, read the on-screen text "
            "with local OCR, and append only new lines to a text file."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "target",
        help="YouTube URL (live or normal video), another yt-dlp URL, or a local video file",
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("on_screen_text.txt"),
        help="diff text file to append new lines to",
    )
    p.add_argument("--version", action="version", version=f"ytframe-ocr {__version__}")

    g = p.add_argument_group("frame sampling")
    g.add_argument("--interval", type=float, default=2.0, help="seconds between OCR'd frames")
    g.add_argument("--width", type=int, default=1280, help="processed frame width")
    g.add_argument("--height", type=int, default=720, help="processed frame height")
    g.add_argument(
        "--crop",
        type=_crop,
        default=None,
        metavar="X,Y,W,H",
        help="only OCR this region of the processed frame",
    )
    g.add_argument("--start", type=float, default=0.0, help="start offset in seconds (VOD only)")
    g.add_argument("--max-frames", type=int, default=None, help="stop after N OCR'd frames")

    o = p.add_argument_group("OCR")
    o.add_argument("--ocr", choices=["auto", "rapidocr", "tesseract"], default="auto")
    o.add_argument("--lang", default=None, help="OCR language (eng/en, de, chi_sim, ...)")
    o.add_argument(
        "--min-confidence",
        type=float,
        default=0.35,
        help="drop OCR lines below this confidence (0-1 scaled)",
    )
    o.add_argument(
        "--min-chars", type=int, default=2, help="ignore recognised text shorter than this"
    )
    o.add_argument(
        "--preprocess",
        choices=["none", "contrast"],
        default="none",
        help="grayscale + autocontrast before OCR",
    )
    o.add_argument(
        "--upscale", type=float, default=1.0, help="upscale frames before OCR (helps small text)"
    )

    d = p.add_argument_group("dedupe / output")
    d.add_argument("--format", dest="out_format", choices=list(FORMATS), default="timestamped")
    d.add_argument(
        "--similarity",
        type=float,
        default=0.85,
        help="in (0, 1]; 1.0 skips only exact repeats, lower also skips near-identical OCR noise",
    )
    d.add_argument(
        "--dedupe-window",
        type=int,
        default=1,
        help="how many recent entries to compare against (1 = consecutive only)",
    )
    d.add_argument(
        "--save-frames",
        type=Path,
        default=None,
        help="also write a JPEG of every frame that produced a new line",
    )

    s = p.add_argument_group("stream")
    s.add_argument(
        "--format-selector",
        default=None,
        help="yt-dlp format string (default prefers <=720p HLS)",
    )
    s.add_argument(
        "--cookies", default=None, help="Netscape cookies.txt for age/region gated videos"
    )
    s.add_argument("--cookies-from-browser", default=None, help="e.g. chrome, firefox, edge")
    s.add_argument("--ffmpeg", default=None, help="path to ffmpeg if not on PATH")
    s.add_argument(
        "--stall-timeout",
        type=float,
        default=45.0,
        help="seconds without frames before a live stream is reconnected",
    )
    s.add_argument(
        "--reconnect-delay",
        type=float,
        default=3.0,
        help="seconds to wait before re-resolving a live stream",
    )
    s.add_argument(
        "--max-reconnects", type=int, default=100, help="give up after this many reconnects"
    )

    p.add_argument("-v", "--verbose", action="count", default=0, help="-v progress, -vv debug")
    p.add_argument("-q", "--quiet", action="store_true", help="only errors")
    return p


def _configure_logging(verbose: int, quiet: bool) -> None:
    if quiet:
        level = logging.ERROR
    elif verbose >= 2:
        level = logging.DEBUG
    else:
        level = logging.INFO
    logging.basicConfig(level=level, format="%(message)s", stream=sys.stdout)


def _validate(args: argparse.Namespace) -> str:
    """Return an error message, or '' when the options are consistent."""
    if args.interval <= 0:
        return "--interval must be greater than 0"
    if args.max_frames is not None and args.max_frames < 1:
        return "--max-frames must be at least 1"
    if args.dedupe_window < 1:
        return "--dedupe-window must be at least 1"
    if not 0.0 < args.similarity <= 1.0:
        return "--similarity must be in (0, 1]"
    if args.width <= 0 or args.height <= 0:
        return "--width and --height must be positive"
    if args.crop:
        x, y, w, h = args.crop
        if x + w > args.width or y + h > args.height:
            return f"--crop {x},{y},{w},{h} is outside the {args.width}x{args.height} frame"
    return ""


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose, args.quiet)

    problem = _validate(args)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2

    cfg = PipelineConfig(
        target=args.target,
        output=args.output,
        interval=args.interval,
        width=args.width,
        height=args.height,
        crop=args.crop,
        start=args.start,
        max_frames=args.max_frames,
        ocr=args.ocr,
        lang=args.lang,
        min_confidence=args.min_confidence,
        min_chars=args.min_chars,
        preprocess=args.preprocess,
        upscale=args.upscale,
        similarity=args.similarity,
        dedupe_window=args.dedupe_window,
        out_format=args.out_format,
        save_frames=args.save_frames,
        format_selector=args.format_selector,
        cookies=args.cookies,
        cookies_from_browser=args.cookies_from_browser,
        ffmpeg=args.ffmpeg,
        stall_timeout=args.stall_timeout,
        reconnect_delay=args.reconnect_delay,
        max_reconnects=args.max_reconnects,
    )

    try:
        run(cfg)
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
        return 130
    except (SourceError, FFmpegNotFound, OcrUnavailable, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

"""Command line entry point for code mode: ``ytframe-code <url>``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__
from .codeclean import EXTENSIONS
from .codepipeline import LINE_NUMBER_MODES, CodeConfig, run_code
from .ffmpeg import FFmpegNotFound
from .ocr import OcrUnavailable
from .source import SourceError


def _crop(value: str) -> tuple[int, int, int, int]:
    parts = value.replace(" ", "").split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("region must be x,y,w,h")
    try:
        x, y, w, h = (int(p) for p in parts)
    except ValueError:
        raise argparse.ArgumentTypeError("region values must be integers") from None
    if min(x, y) < 0 or w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("region needs x,y >= 0 and w,h > 0")
    return x, y, w, h


def _fractions(value: str) -> tuple[float, float, float, float]:
    parts = value.replace(" ", "").split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("fractions must be fx,fy,fw,fh")
    try:
        values = tuple(float(p) for p in parts)
    except ValueError:
        raise argparse.ArgumentTypeError("fraction values must be numbers") from None
    if any(v < 0 or v > 1 for v in values) or values[2] <= 0 or values[3] <= 0:
        raise argparse.ArgumentTypeError("fractions must be in 0..1 with w,h > 0")
    return values  # type: ignore[return-value]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ytframe-code",
        description=(
            "Watch a coding tutorial locally, read the code inside the editor, and "
            "keep numbered local source files in sync with it (001_name.py, "
            "002_name.java, ...)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "target",
        help="YouTube URL (live or normal video), another yt-dlp URL, or a local video file",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("captured_code"),
        help="folder for the numbered files (one per editor tab in the video)",
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="write ONE file at this path instead of a numbered folder",
    )
    p.add_argument(
        "--ext",
        choices=["auto", *EXTENSIONS],
        default="auto",
        help="file extension to use; auto sniffs the language from the code",
    )
    p.add_argument(
        "--no-clean",
        action="store_true",
        help="keep junk lines (tab bar, breadcrumbs, stray keys) instead of blanking them",
    )
    p.add_argument(
        "--no-repair",
        action="store_true",
        help="do not put back missing ';', quotes, braces or indentation",
    )
    p.add_argument(
        "--plain-names",
        action="store_true",
        help="name files Main.java instead of 001_Main.java (Java needs this to compile)",
    )
    p.add_argument("--version", action="version", version=f"ytframe-code {__version__}")

    r = p.add_argument_group("focus")
    r.add_argument(
        "--region",
        type=_crop,
        default=None,
        metavar="X,Y,W,H",
        help="editor rectangle in the processed frame (default: detect it)",
    )
    r.add_argument(
        "--region-frac",
        type=_fractions,
        default=None,
        metavar="FX,FY,FW,FH",
        help="same rectangle as 0..1 fractions of the frame, resolution independent",
    )
    r.add_argument(
        "--line-numbers",
        choices=list(LINE_NUMBER_MODES),
        default="auto",
        help="read the editor gutter to place absolute line numbers (auto/off)",
    )
    r.add_argument(
        "--keep-popups",
        action="store_true",
        help="read frames even when a hover hint or a popup covers the code",
    )
    r.add_argument("--probe", action="store_true", help="analyse one frame, print it, then exit")

    f = p.add_argument_group("frame sampling")
    f.add_argument("--interval", type=float, default=2.0, help="seconds between OCR'd frames")
    f.add_argument("--width", type=int, default=1280, help="processed frame width")
    f.add_argument("--height", type=int, default=720, help="processed frame height")
    f.add_argument("--start", type=float, default=0.0, help="start offset in seconds (VOD only)")
    f.add_argument("--max-frames", type=int, default=None, help="stop after N OCR'd frames")
    f.add_argument(
        "--upscale",
        type=float,
        default=2.0,
        help="scale the editor crop before OCR (small code reads much better)",
    )

    o = p.add_argument_group("reconstruction")
    o.add_argument("--ocr", choices=["auto", "rapidocr", "tesseract"], default="auto")
    o.add_argument("--lang", default=None, help="OCR language (eng/en, de, chi_sim, ...)")
    o.add_argument(
        "--preprocess",
        choices=["none", "contrast"],
        default="contrast",
        help="grayscale + autocontrast before OCR",
    )
    o.add_argument(
        "--min-confidence",
        type=float,
        default=0.35,
        help="ignore OCR lines below this confidence",
    )
    o.add_argument(
        "--min-line-confidence",
        type=float,
        default=0.0,
        help="never store a line read with less confidence than this",
    )
    o.add_argument(
        "--decay",
        type=float,
        default=0.6,
        help="how fast older reads of a line are forgotten (0-1, higher = stickier)",
    )

    s = p.add_argument_group("stream")
    s.add_argument(
        "--save-frames",
        type=Path,
        default=None,
        help="also write a JPEG whenever the file changes",
    )
    s.add_argument(
        "--format-selector", default=None, help="yt-dlp format string (default prefers <=720p HLS)"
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
    if args.interval <= 0:
        return "--interval must be greater than 0"
    if args.max_frames is not None and args.max_frames < 1:
        return "--max-frames must be at least 1"
    if args.width <= 0 or args.height <= 0:
        return "--width and --height must be positive"
    if args.upscale < 1.0:
        return "--upscale must be at least 1"
    if not 0.0 < args.decay <= 1.0:
        return "--decay must be in (0, 1]"
    if args.region and args.region_frac:
        return "use either --region or --region-frac, not both"
    if args.region:
        x, y, w, h = args.region
        if x + w > args.width or y + h > args.height:
            return f"--region {x},{y},{w},{h} is outside the {args.width}x{args.height} frame"
    return ""


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose, args.quiet)

    problem = _validate(args)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2

    cfg = CodeConfig(
        target=args.target,
        output=args.output,
        out_dir=args.out_dir,
        ext=args.ext,
        clean=not args.no_clean,
        repair=not args.no_repair,
        numbered=not args.plain_names,
        ignore_popups=not args.keep_popups,
        region=args.region,
        region_frac=args.region_frac,
        line_numbers=args.line_numbers,
        decay=args.decay,
        min_line_confidence=args.min_line_confidence,
        probe=args.probe,
        interval=args.interval,
        width=args.width,
        height=args.height,
        start=args.start,
        max_frames=args.max_frames,
        ocr=args.ocr,
        lang=args.lang,
        min_confidence=args.min_confidence,
        preprocess=args.preprocess,
        upscale=args.upscale,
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
        run_code(cfg)
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
        return 130
    except (SourceError, FFmpegNotFound, OcrUnavailable, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

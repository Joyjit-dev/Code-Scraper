"""End-to-end self test that needs no network: builds a synthetic video with
PIL-drawn captions, then runs the real pipeline (ffmpeg -> OCR -> diff file).

    python scripts/selftest.py [--keep]

Timeline (1 frame per second for 12s):
    0-3s  "CHANNEL SEVEN NEWS"      (4 identical frames -> debounce)
    4-7s  "MARKETS CLOSE HIGHER"    (4 identical frames)
    8-11s "BREAKING: STORM WARNING" (4 identical frames)
Expect exactly 3 lines in the output file.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ytframe_ocr.ffmpeg import find_ffmpeg  # noqa: E402
from ytframe_ocr.pipeline import PipelineConfig, run  # noqa: E402

CAPTIONS = [
    ("CHANNEL SEVEN NEWS", 4),
    ("MARKETS CLOSE HIGHER", 4),
    ("BREAKING: STORM WARNING", 4),
]
W, H = 1280, 720


def load_font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_frames(directory: Path) -> int:
    font = load_font(72)
    small = load_font(36)
    n = 0
    for caption, repeats in CAPTIONS:
        for _ in range(repeats):
            img = Image.new("RGB", (W, H), (18, 22, 34))
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, H - 190, W, H], fill=(10, 12, 20))
            bbox = draw.textbbox((0, 0), caption, font=font)
            x = (W - (bbox[2] - bbox[0])) // 2
            draw.text((x, H - 140), caption, font=font, fill=(255, 255, 255))
            draw.text((40, 40), "LIVE", font=small, fill=(230, 60, 60))
            img.save(directory / f"f{n:04d}.png")
            n += 1
    return n


def build_video(frames_dir: Path, out: Path, count: int) -> None:
    ffmpeg = find_ffmpeg()
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-framerate", "1", "-i", str(frames_dir / "f%04d.png"),
        "-frames:v", str(count), "-pix_fmt", "yuv420p", str(out),
    ]
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep the temp workspace")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="ytframe-selftest-"))
    frames_dir = tmp / "src_frames"
    frames_dir.mkdir()
    video = tmp / "sample.mp4"
    count = render_frames(frames_dir)
    build_video(frames_dir, video, count)
    print(f"built {video} ({count} frames)")

    out = tmp / "on_screen_text.txt"
    cfg = PipelineConfig(
        target=str(video),
        output=out,
        interval=1.0,
        width=1280,
        height=720,
        ocr="auto",
        min_confidence=0.35,
        similarity=0.85,
    )
    stats = run(cfg)
    lines = [ln for ln in out.read_text().splitlines() if ln.strip()]

    print("\n--- diff file ---")
    print("\n".join(lines))
    print("-----------------")
    print(f"frames={stats.frames} entries={stats.entries} duplicates={stats.duplicates}")

    def key(text: str) -> str:
        return "".join(ch for ch in text.casefold() if ch.isalnum())

    expected_texts = [c for c, _ in CAPTIONS]
    got_texts = [ln.split("] ", 1)[-1] for ln in lines]
    ok = len(lines) == 3 and all(
        key(want) in key(got) for want, got in zip(expected_texts, got_texts)
    )
    if not ok:
        print("FAIL: expected 3 deduped caption lines matching the source captions")
        print("expected:", expected_texts)
        print("got     :", got_texts)
        if not args.keep:
            print(f"(artifacts kept at {tmp})")
        return 1
    print("PASS: 12 frames OCR'd into 3 deduplicated lines")
    if not args.keep:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

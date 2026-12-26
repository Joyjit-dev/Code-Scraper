"""End-to-end check for code mode, with no network and no real video.

Renders a fake coding tutorial (editor with line numbers, terminal, webcam,
caption) that also opens a second file in a new tab, muxes the frames into an
H.264 video with ffmpeg, then runs the real code pipeline over it with the real
OCR model and compares the numbered output files against the code that was
drawn.

    python scripts/selftest_code.py [--save DIR]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from PIL import Image  # noqa: E402

from screenfix import render_screen  # noqa: E402
from ytframe_ocr.codepipeline import CodeConfig, run_code  # noqa: E402
from ytframe_ocr.ffmpeg import find_ffmpeg  # noqa: E402

CODE = [
    "users = {}",                                  # 18
    "",                                            # 19
    'users["ravi@gmail.com"] = "Ravi Sharma"',     # 20
    'users["priya@gmail.com"] = "Priya Sharma"',   # 21
    "print(users)",                                # 22
    'del users["chirag@gmail.com"]',               # 23
    "print(users.keys())",                         # 24
    "    print(users.values())",                   # 25
    "print(users.items())",                        # 26
]

# the second file the presenter opens in a new tab (line numbers restart at 1)
FINDER = [
    "def find(names, target):",           # 1
    "    left, right = 0, len(names) - 1", # 2
    "    while left <= right:",            # 3
    "        middle = (left + right) // 2",# 4
    "        if names[middle] == target:",  # 5
    "            return middle",            # 6
    "    return -1",                       # 7
]

# (how many frames, which lines are visible, first visible line number)
SCENES = [
    (10, [], 1),  # intro: no coding window yet, every frame must be skipped
    (10, CODE[0:4], 18),
    (10, CODE[0:7], 18),
    (12, CODE[2:9], 20),
    (12, FINDER, 1),  # new tab -> must become the second numbered file
]

FPS = 5
INTERVAL = 1 / FPS


def build_video(directory: Path, ffmpeg: str) -> Path:
    index = 0
    for count, lines, first_number in SCENES:
        image, _layout = render_screen(lines, first_number=first_number)
        for _ in range(count):
            Image.fromarray(image).save(directory / f"frame_{index:04d}.png")
            index += 1

    video = directory / "tutorial.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-framerate", str(FPS), "-i", str(directory / "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
        ],
        check=True,
    )
    return video


# OCR of code from video is close to, but not exactly, lossless: a thin
# character at the very end of a line can be dropped by the recogniser. The
# check therefore requires the right structure plus this much text similarity.
MIN_SIMILARITY = 0.97


def compare(captured: str, expected: str, first_number: int = 18) -> tuple[float, int, int, list[str]]:
    got = captured.splitlines()
    want = expected.splitlines()
    problems: list[str] = []
    exact = 0
    for offset, line in enumerate(want):
        number = first_number + offset
        match = got[offset] if len(got) > offset else "<missing>"
        if match == line:
            exact += 1
        else:
            problems.append(f"  line {number}: expected {line!r}\n              got      {match!r}")
    if len(got) != len(want):
        problems.append(f"  expected {len(want)} lines, captured {len(got)}")
    ratio = SequenceMatcher(None, captured, expected, autojunk=False).ratio()
    return ratio, exact, len(want), problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, default=None, help="keep the video and output here")
    args = parser.parse_args()

    ffmpeg = find_ffmpeg()
    workdir = args.save or Path(tempfile.mkdtemp(prefix="ytframe-code-selftest-"))
    workdir.mkdir(parents=True, exist_ok=True)
    frames_dir = workdir / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir()

    print(f"ffmpeg: {ffmpeg}")
    print(f"workdir: {workdir}")
    video = build_video(frames_dir, ffmpeg)
    out_dir = workdir / "captured"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    stats = run_code(
        CodeConfig(
            target=str(video),
            out_dir=out_dir,
            interval=INTERVAL,
            upscale=2.0,
            preprocess="contrast",
            min_confidence=0.3,
        )
    )

    parts = [
        ("\n".join(CODE) + "\n", 18),
        ("\n".join(FINDER) + "\n", 1),
    ]
    files = sorted(path for path in out_dir.iterdir() if path.is_file())
    print(f"\n--- captured files in {out_dir} ---")
    for path in files:
        print(f"[name] {path.name}")
        print(path.read_text())
    print("--- expected ---")
    for text, _ in parts:
        print(text)

    print(
        f"frames={stats.frames} lines={stats.lines} rewrites={stats.rewrites} "
        f"files={len(files)} region={stats.region}"
    )

    failures: list[str] = []
    if len(files) != len(parts):
        failures.append(f"expected {len(parts)} numbered files, got {len(files)}")
        names = [path.name for path in files]
    else:
        names = [path.name for path in files]
        for index, ((expected, first_number), path) in enumerate(zip(parts, files)):
            if not path.name.startswith(f"{index + 1:03d}_"):
                failures.append(f"{path.name} is not file number {index + 1}")
            if path.suffix != ".py":
                failures.append(f"{path.name} has the wrong extension")
            captured = path.read_text()
            ratio, exact, total, problems = compare(captured, expected, first_number)
            print(
                f"{path.name}: exact_lines={exact}/{total} similarity={ratio:.4f}"
            )
            if problems:
                print("line differences:")
                print("\n".join(problems))
            missing = any("<missing>" in problem for problem in problems)
            if missing or ratio < MIN_SIMILARITY:
                failures.append(
                    f"{path.name}: similarity {ratio:.4f} (need {MIN_SIMILARITY})"
                )

    print(f"names={names}")
    if failures:
        print("FAIL: " + "; ".join(failures))
        return 1
    print("PASS: both numbered files match the screen (structure and text)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

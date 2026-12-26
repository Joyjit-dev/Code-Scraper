# ytframe-ocr

Watch a coding tutorial (or live stream) on your own machine, read the code inside
the **editor pane**, and keep local source files rewritten so they always match
the code on screen.

Everything runs locally: `yt-dlp` resolves the stream, `ffmpeg` grabs frames, a
local OCR model (RapidOCR ONNX or Tesseract) reads them. No cloud, no API keys, no
uploads. The clean-up and the repair are plain rules, not a language model:
nothing extra to download and nothing extra to wait for.

```
ytframe-code "https://www.youtube.com/watch?v=VIDEO_ID"
```

Every editor tab the presenter opens becomes its own numbered file, in the order
the video showed it, with the extension taken from the code and the name from the
first function or class. Each file is rewritten in place as the presenter types:

```
captured_code/
├── 001_code.py         # the dict example (was dict.py in the video)
└── 002_find.py         # the new tab opened later (binary search)
```

```python
users = {}

users["ravi@gmail.com"] = "Ravi Sharma"
users["priya@gmail.com"] = "Priya Sharma"
print(users)
del users["chirag@gmail.com"]
print(users.keys())
    print(users.values())
print(users.items())
```

Two modes, one engine:

| command | what it does | output |
| --- | --- | --- |
| `ytframe-code` | captures the **code editor** only | numbered source files (`001_name.py`, `002_name.java`, ...) |
| `ytframe-ocr` | captures **any on-screen text** (captions, tickers, slides) | appends only new lines to a text file |

## Quick start

```bash
# 1. unzip and enter the project
unzip ytframe-ocr.zip
cd ytframe-ocr

# 2. virtual environment
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# Windows cmd:         .venv\Scripts\activate.bat

# 3. install (RapidOCR + bundled ffmpeg fallback; ~300 MB, one time)
pip install -e .

# 4. capture the code from a tutorial (live or a normal video)
ytframe-code "https://www.youtube.com/watch?v=VIDEO_ID"
```

That writes `captured_code/001_<name>.<ext>`, `captured_code/002_<name>.<ext>`, ...
Use `--out-dir my_project` to pick another folder, `--ext py` to force the
extension, or `-o main.py` to get the old single-file output instead.

The first run loads the OCR model (a few seconds). Ctrl+C stops it; the file holds
the last complete state. Try it with no network first:

```bash
python scripts/selftest_code.py    # builds a tutorial video, captures it, checks the file
python scripts/selftest.py         # caption mode
```

## Pointing it at the editor

Code mode ignores the terminal, the webcam bubble, the file explorer and the
title bar. It does that in two steps.

**1. Auto-detect (default).** The frame is split into text blocks; a block whose
line pitch is regular *and* which has a column of consecutive line numbers is
taken as the editor. The region grows automatically when more code scrolls in.
On a clean screen recording this works with no options at all.

Frames that do not show the editor are **skipped, not guessed at**: the intro, a
title card, a full-screen slide, the webcam. Nothing is written until a pane with
a line-number gutter is on screen, and if the video cuts away from the code later
the tool simply waits again instead of saving whatever text happened to be there.

**2. `--region` (exact).** When the detection is wrong (unusual theme, no line
numbers, terminal in the same pane), give it the rectangle explicitly. Use
`--probe` to see what it is reading before committing:

```bash
ytframe-code "<url>" --probe --region 350,60,600,320 -o dict.py
```

```
editor region: --region 350,60,600,320 (6 text rows, line numbers detected)
gutter: 78px | char width: 24.1px | 7 lines read
  18  0.98  'users = {}'
  20  0.99  'users["ravi@gmail.com"] = "Ravi Sharma'
  ...
```

Coordinates are pixels in the **processed frame** (1280x720 by default, the video
letterboxed into it). Two ways to get them:

- `--region x,y,w,h` — pixels.
- `--region-frac fx,fy,fw,fh` — fractions of the frame (0..1), so the same numbers
  work at any resolution. For a VS Code window with the explorer on the left, the
  editor is usually about `--region-frac 0.26,0.09,0.47,0.49`; verify with `--probe`.

`--probe` analyses one frame, prints every line it read with its confidence plus
the reconstructed file, and exits — fast enough to iterate on.

Other focusing tools:

| flag | why |
| --- | --- |
| `--line-numbers off` | no gutter on screen: place lines by matching content instead of absolute numbers |
| `--upscale 3` | small or blurry code (read it bigger before OCR) |
| `--min-confidence 0.5` | ignore faint text; lower it to catch dim text |
| `--interval 1` | capture more often (better voting on fast typing) |
| `--decay 0.4` | forget older reads faster (lines change quickly) |

## Numbered files and clean-up

The output is a **folder of numbered files**, not one growing text dump:

- **One file per editor tab.** The tool watches the line-number gutter: when it
  restarts at `1` with different text, a new tab is on screen, so the current file
  is finished and the next number starts. A **jump** also counts: when the gutter
  shows line numbers this file cannot have (the presenter Ctrl+clicks into a
  library file and the numbers start at `64`), that is a different document. Two
  frames in a row must agree before a new file opens, so one garbled read never
  splits a file. If a tab is shown again later (the presenter scrolls back), the
  same file is continued, not duplicated.
- **Numbered in video order:** `001_`, `002_`, `003_`, ...
- **Extension from the code:** `.py`, `.c`, `.cpp`, `.java`, `.js`, `.ts`, `.go`,
  `.rs`, `.cs`, `.rb`, `.php`, `.html`, `.css`, `.sql`, `.sh`, or `.txt` when
  nothing is recognisable. `--ext` overrides it.
- **Name from the first definition:** `def find(...)` gives `002_find.py`,
  `class Node` gives `003_node.py`. Java and C# keep the class case
  (`001_Main.java`), because the compiler matches the class name to the file
  name. Use `--plain-names` for `Main.java` with no number, which `javac` needs.

Junk that OCR picks up from the window around the code is **blanked, not
written**. The line is kept (as an empty line) so the file keeps the video's line
numbering. The hard-coded rules drop:

- the tab bar, breadcrumbs and banners (`Extension:Bearded Theme …`,
  `o_logarithm.py-Complexity Analysis`, `|Click and drag …`),
- title cards and any other prose line with no code punctuation,
- hover hints and panel text, which are the editor talking, not the code
  (`Prints the values to a stream …`, `string appended after the last value`,
  `Emoji and more`, `Kaomoji`, `Open Chat`, `Build with Agent`, `Sign In`),
- a file tab or title on its own (`coffee.py`),
- stray keystrokes (`5555`, `iiijiji`), rows of lone letters, very long runs of
  letters,
- extra blank lines and trailing spaces.

`--no-clean` turns all of that off. Clean-up never changes characters inside a
line it keeps: it decides full-line junk or nothing.

## Popups over the code

While the presenter types, the editor puts things on top of the code: a hover
hint over `print(`, an autocomplete list, a chat bubble, a context menu. Their
text is not the code, and reading it produces the worst kind of error - lines
that look like code but are the tool's own help text.

The tool looks for that before it reads a frame (`coderegion.has_popup`): a popup
is a large rectangle of one colour lying on the editor, so rows and columns that
are mostly "some other colour" outline it. When it covers about a sixth of the
editor, the frame is skipped and the log says so:

```
14 frame(s) skipped so far - still no code on screen (frame 210)
```

The line stays in the file at its number from the last clean frame, so nothing
shifts. `--keep-popups` reads those frames anyway, for a video where a panel is
open all the time.

A frame whose line numbers do not line up with the code rows is also skipped,
not guessed at. Guessing the position is what used to append a second copy of
the whole file.

## Repair: the punctuation OCR drops

Screen OCR loses small marks: the `;` at the end of a statement, the closing `"`
of a string, the last `}` of a class, and the leading spaces of an indent. A file
with every word right can still fail to compile. The repair pass (`coderepair.py`)
puts those marks back where the line itself proves they belong:

- **Missing `;`** after a statement, an `import` or a field. Never after a block
  opener, a comment, a label, an `if`/`for` header, or a method signature (a `;`
  there would turn the method into an abstract declaration).
- **Lost quote:** a line with an odd number of `"` gets its closing quote back.
  Docstring delimiters (`"""`) are left alone.
- **Stray bracket** after a finished statement (`stack.pop();[`) is dropped. A
  lone `}` closing a block, or a trailing `{`, is normal code and stays.
- **Unbalanced braces** at the end of the file are closed.
- **Indentation is rebuilt** from brace depth (4 spaces). OCR indentation is never
  exact, so this makes every captured C-like file consistent.
- **Full-width and broken glyphs** (`（ ） ； 水`) become their ASCII form.

The repair never changes a word of the code, and running it twice gives the same
file as running it once. It applies to C-style languages (`.java`, `.c`, `.cpp`,
`.cs`, `.js`, `.ts`, `.php`, `.rs`) and to Go; Python gets only the quote and
stray-bracket fixes, because rebuilt indentation would change its meaning.
`--no-repair` turns the whole pass off. The log prints what was put back, file by
file:

```
repaired 001_Main.java: 3 ';', 1 quote(s), 1 brace(s), 1 stray char(s) put back
```

## How the capture works

1. **Region** — the editor rectangle, detected or given.
2. **Gutter split** — the line-number column is found by the empty gap before the
   code and OCR'd separately. This matters twice: the digits would otherwise fuse
   into the code (`18 print(users)`), and the numbers are what lets the tool know
   *which* line it is looking at.
3. **Character grid** — each line is rebuilt from its box geometry: the left edge
   gives the indentation in characters, the box width calibrates pixels-per-character,
   and multi-token lines are joined at the right columns. An indent measured within
   one character of a multiple of 4 is snapped to it, so a 4-space Python indent
   measured as 3 spaces stays valid code.
4. **Voting** — every visible line is read many times while the presenter talks.
   Reads are tallied (whole-line, plus per-column fallback) with recent reads
   weighted more, so a garbled character loses to the repeated clean reading, and
   a line being typed converges on its finished form.
5. **Absolute placement** — the gutter numbers place each line at its real line
   number, so scrolling, blank lines and edits land in the right place.
6. **Numbered output** — each tab is written to its own numbered file; a new tab
   is detected when the gutter restarts at 1, or jumps to line numbers this file
   cannot have.
7. **Clean, repair, write** — junk lines are blanked, missing punctuation is put
   back, and the file is replaced (temp file + `os.replace`) only when its content
   changes. It is never appended to, and an editor watching it never sees a
   half-written file.

Unsure characters are not guessed at: at the end the tool prints how many lines
had *disagreeing* reads, so you know which few lines to glance at.

## Options

`ytframe-code`:

| flag | default | meaning |
| --- | --- | --- |
| `--out-dir` | `captured_code` | folder for the numbered files |
| `-o, --output` | – | write one file at this path instead of a numbered folder |
| `--ext` | `auto` | force the extension (`py`, `c`, `java`, ...) |
| `--no-clean` | off | keep junk lines instead of blanking them |
| `--no-repair` | off | do not put back missing `;`, quotes, braces or indentation |
| `--plain-names` | off | `Main.java` instead of `001_Main.java` (Java needs this to compile) |
| `--keep-popups` | off | read frames even when a hover hint or popup covers the code |
| `--region X,Y,W,H` | auto | editor rectangle in the processed frame |
| `--region-frac FX,FY,FW,FH` | – | same rectangle as 0..1 fractions |
| `--line-numbers` | `auto` | `auto` reads the gutter, `off` matches by content |
| `--probe` | off | analyse one frame, print it, exit |
| `--interval` | `2.0` | seconds between OCR'd frames |
| `--width/--height` | `1280/720` | size every frame is letterboxed to |
| `--upscale` | `2.0` | scale the editor crop before OCR |
| `--preprocess` | `contrast` | `contrast` = grayscale + autocontrast; `none` = raw pixels |
| `--min-confidence` | `0.35` | ignore OCR lines below this score |
| `--min-line-confidence` | `0.0` | never store a line read below this |
| `--decay` | `0.6` | how fast older reads of a line are forgotten |
| `--max-frames`, `--start` | – | stop after N frames / start at second S (VOD) |
| `--save-frames DIR` | – | JPEGs of frames that changed the file |
| `--ocr`, `--lang` | `auto` | `rapidocr` or `tesseract`, language hint |
| `--format-selector`, `--cookies`, `--cookies-from-browser` | – | yt-dlp passthrough |
| `--ffmpeg`, `--stall-timeout`, `--reconnect-delay`, `--max-reconnects` | auto | stream plumbing |
| `-v`, `-vv`, `-q` | info | progress / debug / errors only |

## How accurate is it?

On the synthetic tutorial used by `scripts/selftest_code.py` (720p H.264, code
font ~20px) all 9 lines of the first tab are captured as `001_code.py` and all 7
lines of the second tab as `002_find.py`, each in the right order, with the right
indentation and character-for-character (similarity 1.0000). A thin closing quote
at the very end of a line used to be dropped by the recogniser; the repair pass
now puts it back.

Spurious spacing before brackets (`print(users )`) is cleaned up outside string
literals and comments, where it cannot change data. The transcript of the video's
speech is never written: only the editor pane is read.

Accuracy improves with a sharper source: 1080p footage, a tight `--region` and
`--upscale 3` beat 720p. The tool reports lines whose reads disagreed so you can
check just those. It does **not** invent characters, and it will not "fix" code
it thinks is wrong.

This is a capture tool, not an oracle: expect to proof-read before running
captured code, exactly as you would with any screen-scraped source.

## Caption mode (`ytframe-ocr`)

For anything that is not code — broadcast captions, score tickers, chat overlays,
slide titles:

```bash
ytframe-ocr "https://www.youtube.com/watch?v=VIDEO_ID" -o live_text.txt
```

A caption that stays on screen for 40 frames is written once; when it changes, the
new text is appended. The file is a running diff, never overwritten.

```bash
ytframe-ocr ./recording.mp4 --interval 1 --crop 0,560,1280,160 -o out.txt -v
```

`--crop x,y,w,h` restricts OCR to a band of the processed frame (faster, and no
false positives from background text). Stop with `--max-frames N`, `--start S` or
Ctrl+C; re-running against the same file resumes without repeating its last line.

Caption options in brief: `--format timestamped|plain|jsonl`, `--similarity` in
(0, 1] (1.0 = only exact repeats are skipped, lower also drops near-identical OCR
noise), `--dedupe-window N` (compare against the last N entries instead of just
the previous one), `--save-frames DIR`. Timestamps are media time for videos and
wall-clock time for live streams.

## Install details

- Python 3.9+, ~300 MB disk for the OCR model and OpenCV.
- `ffmpeg`: taken from `--ffmpeg`, `$FFMPEG_BINARY`, `PATH`, or the static build
  shipped by `imageio-ffmpeg` (installed by default).
- Optional extras: `pip install -e ".[tesseract]"` for the Tesseract backend
  (also needs the `tesseract` binary), `pip install -e ".[dev]"` for pytest.
- **Headless Linux / containers:** RapidOCR depends on the GUI `opencv-python`
  wheel, which needs `libGL`/`libxcb`. Install those system libs, or swap the wheel:
  `pip uninstall -y opencv-python && pip install --force-reinstall --no-deps opencv-python-headless`
  (the `--force-reinstall` matters: uninstalling one wheel can remove `cv2` files
  that the other owns).

## Library use

```python
from pathlib import Path
from ytframe_ocr import CodeConfig, run_code

stats = run_code(CodeConfig(
    target="https://www.youtube.com/watch?v=VIDEO_ID",
    out_dir=Path("captured_code"),   # 001_name.py, 002_name.java, ...
    region=(350, 60, 600, 320),      # or region_frac=(0.26, 0.09, 0.47, 0.49)
    interval=1.5,
    upscale=2.0,
))
print(stats.lines, "code lines,", stats.files, "files,", stats.rewrites, "file updates")
```

Caption mode is `from ytframe_ocr import PipelineConfig, run`.

## Architecture

```
src/ytframe_ocr/
├── cli.py            ytframe-ocr: caption mode CLI
├── codecli.py        ytframe-code: code mode CLI
├── pipeline.py       shared watch loop (resolve, stream, reconnect, stalls) + caption sink
├── codepipeline.py   code sink: region, gutter, rows -> document -> file
├── coderegion.py     finds the editor pane (ink blobs, line pitch, gutter check)
├── codelayout.py     boxes -> text rows, gutter numbers, character grid
├── codecapture.py    voting across frames, document, numbered file writer
├── codeclean.py      junk-line rules, language sniffing, file naming
├── coderepair.py     puts back missing ; quotes braces indentation
├── source.py         yt-dlp resolution of live/VOD URLs
├── ffmpeg.py         ffmpeg discovery + filter chain
├── reader.py         ffmpeg rawvideo -> fixed-size RGB frames, stall watchdog
├── textdiff.py       normalisation + similarity (caption dedupe)
├── store.py          append-only diff text file (caption mode)
├── util.py           time formatting / logging
└── ocr/              backend interface + rapidocr and tesseract implementations
```

Frame flow: yt-dlp gives a direct HLS/HTTPS URL → ffmpeg emits raw RGB24 frames at
`1/interval` fps, letterboxed to a fixed size → a background thread reassembles
them (a queue timeout detects a stalled live stream) → the sink does the work
(OCR + dedupe, or OCR + layout + voting) → append or rewrite.

## Tests

```bash
pip install -e ".[dev]"
pytest                       # 91 tests: layout, voting, region, clean-up, repair, store
python scripts/selftest.py        # caption mode, real ffmpeg + real OCR
python scripts/selftest_code.py   # code mode, real ffmpeg + real OCR
```

The tests render a fake tutorial screen (`tests/screenfix.py`, with a real
monospace font in `tests/fixtures/`) and include an OCR stub whose *text* is known
but whose *geometry* is measured from the pixels, so indentation, blank lines and
scrolling are exercised exactly as in production. The self-tests go through real
H.264 encoding and the real OCR model.

## Troubleshooting

- **`ffmpeg was not found`** — `pip install imageio-ffmpeg`, install ffmpeg, or pass `--ffmpeg`.
- **Nothing is captured / wrong area** — run with `--probe`, then pin `--region` or
  `--region-frac`. Check `--line-numbers off` if the editor has no numbers.
- **It waits through the intro and only starts later** — that is intentional: no
  editor on screen means no file writes. If it never starts, auto-detect is not
  finding a line-number column: use `--probe` and then `--region`, or pass
  `--line-numbers off` (which also lets auto-detect accept a pane without a gutter).
- **The files are full of lines from the tab bar, sidebar or status bar** — the
  region is too big. Run `--probe` and pin `--region`/`--region-frac` to the code
  area only. Junk that still gets through is blanked by the rules in
  `codeclean.py` (see *Numbered files and clean-up*).
- **Lines from the hover hint or an autocomplete list are in the file** — the
  popup was open for many frames and covered the code. That is now skipped by
  default; keep `--upscale 3` so the clean frames read well. The old fix is a
  tighter `--region`, so a popup that opens *outside* it cannot be read.
- **All the code landed in one file** — the editor never restarted the gutter at
  1 and never jumped, so there was no visible sign of the tab change. Use one run
  per tab, or `--region` on the tab row is not enough: a new tab needs the
  gutter to restart or jump.
- **The captured Java file does not compile because of its name** — `javac`
  needs `Main.java` for `public class Main`. Add `--plain-names`.
- **Lines are blank** — the text is too small or dim: `--upscale 3`,
  `--min-confidence 0.2`, or a bigger `--width/--height`.
- **"Sign in to confirm you're not a bot"** — `pip install -U yt-dlp`; for
  age/region-gated videos use `--cookies-from-browser chrome`.
- **`libxcb.so.1` / `libGL.so.1` missing** — headless Linux, see the install note above.
- **Live stream keeps reconnecting** — raise `--stall-timeout` or lower `--interval`.
- **`command not found: ytframe-code`** — the virtualenv is not active, or re-run
  `pip install -e .` (the entry point is created at install time).

## Notes / limitations

- OCR backends are RapidOCR and Tesseract. EasyOCR is not used on purpose: it
  duplicates RapidOCR while adding a multi-GB torch dependency.
- Captured code is a best-effort reconstruction; check the lines the tool flags.
  Only run captured code you understand.
- One editor pane per run. Two panes side by side are ambiguous — use `--region`.
- Files appear in the order the video showed them. If the presenter jumps back to
  an earlier tab, that file is continued; a tab that is never shown again keeps
  what was read from it.
- The region must stay in the same place; a window that moves or resizes mid-video
  will confuse it (re-run with the new `--region`).
- Live streams are followed at the live edge; content missed while reconnecting is
  not backfilled. YouTube's terms and the rights of the content you capture are
  your responsibility.

MIT licensed — see [LICENSE](LICENSE).

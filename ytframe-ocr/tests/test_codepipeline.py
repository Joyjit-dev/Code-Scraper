"""Code mode end to end over rendered screens, with a layout-aware fake OCR."""

from __future__ import annotations

import datetime as _dt

import numpy as np
import pytest

import ytframe_ocr.codepipeline as codepipeline
from screenfix import LayoutOcr, render_screen
from ytframe_ocr.codepipeline import CodeConfig, CodeSink, CodeStats
from ytframe_ocr.ocr.base import OcrLine
from ytframe_ocr.reader import Frame
from ytframe_ocr.source import StreamSource

CODE = [
    "users = {}",
    "",
    'users["ravi@gmail.com"] = "Ravi"',
    'users["priya@gmail.com"] = "Priya"',
    "print(users)",
    'del users["chirag@gmail.com"]',
    "print(users.keys())",
    "    print(users.values())",
    "print(users.items())",
]


def frame(image: np.ndarray, index: int = 0) -> Frame:
    return Frame(
        index=index,
        media_time=float(index),
        wall_time=_dt.datetime(2026, 1, 1, 12, 0, index),
        image=image,
    )


def local_source() -> StreamSource:
    return StreamSource(media_url="/tmp/screen.mp4", page_url="file:///tmp/screen.mp4", local=True)


def make_sink(tmp_path, monkeypatch, engine, *, bundle: bool = False, **overrides) -> CodeSink:
    monkeypatch.setattr(codepipeline, "create_engine", lambda name, lang=None: engine)
    if bundle:
        destination = {"out_dir": tmp_path / "captured", "output": None}
    else:
        destination = {"output": tmp_path / "captured.py"}
    cfg = CodeConfig(
        target="/tmp/screen.mp4",
        interval=1.0,
        upscale=2.0,
        preprocess="contrast",
        gutter_upscale=3.0,
        **destination,
        **overrides,
    )
    return CodeSink(cfg, CodeStats(output=cfg.output or cfg.out_dir))


def test_reconstructs_the_whole_editor_file(tmp_path, monkeypatch):
    image, layout = render_screen(CODE[:6], first_number=18)
    engine = LayoutOcr(layout)
    sink = make_sink(tmp_path, monkeypatch, engine, region=layout.region)

    assert sink.on_frame(frame(image), local_source()) is True

    text = (tmp_path / "captured.py").read_text()
    assert text == "\n".join(CODE[:6]) + "\n"
    # the blank line at 19 exists in the file, not as a stray number
    assert text.splitlines()[1] == ""
    # indentation of line 22 survived
    assert text.splitlines()[4] == "print(users)"
    assert text.splitlines()[5].startswith('del users["chirag@gmail.com"]')


def test_indented_line_keeps_its_indentation(tmp_path, monkeypatch):
    code = ["def show(users):", "    for key in users:", "        print(key)"]
    image, layout = render_screen(code, first_number=1)
    sink = make_sink(tmp_path, monkeypatch, LayoutOcr(layout), region=layout.region)
    sink.on_frame(frame(image), local_source())
    assert (tmp_path / "captured.py").read_text() == "\n".join(code) + "\n"


def test_scrolling_merges_by_absolute_line_number(tmp_path, monkeypatch):
    top_image, top_layout = render_screen(CODE[0:6], first_number=18)
    bottom_image, bottom_layout = render_screen(CODE[3:9], first_number=21)
    engine = LayoutOcr(top_layout)
    sink = make_sink(tmp_path, monkeypatch, engine, region=top_layout.region)

    sink.on_frame(frame(top_image, 0), local_source())
    engine.layout = bottom_layout
    sink.on_frame(frame(bottom_image, 1), local_source())

    assert (tmp_path / "captured.py").read_text() == "\n".join(CODE) + "\n"
    assert sink.stats.lines == 9


def test_typing_settles_on_the_finished_line(tmp_path, monkeypatch):
    image_a, layout_a = render_screen(["print(users"], first_number=22)
    image_b, layout_b = render_screen(["print(users)"], first_number=22)
    engine = LayoutOcr(layout_a)
    sink = make_sink(
        tmp_path,
        monkeypatch,
        engine,
        region=(322, 57, 700, 90),
        decay=0.5,
    )

    sink.on_frame(frame(image_a, 0), local_source())
    sink.on_frame(frame(image_a, 1), local_source())
    engine.layout = layout_b
    sink.on_frame(frame(image_b, 2), local_source())

    text = (tmp_path / "captured.py").read_text()
    assert text == "print(users)\n"
    assert text.count("print") == 1  # rewritten, never appended


def test_unchanged_frame_does_not_rewrite_the_file(tmp_path, monkeypatch):
    image, layout = render_screen(CODE[:3], first_number=18)
    sink = make_sink(tmp_path, monkeypatch, LayoutOcr(layout), region=layout.region)

    sink.on_frame(frame(image, 0), local_source())
    writes = sink.stats.rewrites
    sink.on_frame(frame(image, 1), local_source())

    assert sink.stats.rewrites == writes
    assert sink.stats.duplicates == 1


def test_probe_stops_after_one_frame(tmp_path, monkeypatch, caplog):
    image, layout = render_screen(CODE[:3], first_number=18)
    sink = make_sink(tmp_path, monkeypatch, LayoutOcr(layout), region=layout.region, probe=True)
    caplog.set_level("INFO", logger="ytframe_ocr")

    assert sink.on_frame(frame(image), local_source()) is False
    assert "--region" in caplog.text
    assert "users = {}" in caplog.text


def test_line_numbers_off_falls_back_to_content_alignment(tmp_path, monkeypatch):
    image, layout = render_screen(["a = 1", "b = 2"], first_number=1)
    sink = make_sink(
        tmp_path,
        monkeypatch,
        LayoutOcr(layout),
        region=layout.region,
        line_numbers="off",
    )
    sink.on_frame(frame(image), local_source())
    assert (tmp_path / "captured.py").read_text() == "a = 1\nb = 2\n"


def test_a_new_tab_on_screen_opens_a_new_numbered_file(tmp_path, monkeypatch):
    """The video opens another file: line numbers restart at 1, two files result."""
    show = ["def show(users):", "    for key in users:", "        print(key)"]
    node = ["class Node:", "    def __init__(self):", "        self.value = 0"]
    image_a, layout_a = render_screen(show, first_number=1)
    image_b, layout_b = render_screen(node, first_number=1)
    engine = LayoutOcr(layout_a)
    sink = make_sink(tmp_path, monkeypatch, engine, bundle=True, region=layout_a.region)

    sink.on_frame(frame(image_a, 0), local_source())
    engine.layout = layout_b
    sink.on_frame(frame(image_b, 1), local_source())
    sink.on_frame(frame(image_b, 2), local_source())
    sink.finish()

    files = sorted((tmp_path / "captured").iterdir())
    assert [p.name for p in files] == ["001_show.py", "002_node.py"]
    assert files[0].read_text() == "\n".join(show) + "\n"
    assert files[1].read_text() == "\n".join(node) + "\n"


def test_one_stray_frame_does_not_split_the_file(tmp_path, monkeypatch):
    """A single frame that reads as a different file is replayed, not published."""
    show = ["def show(users):", "    for key in users:", "        print(key)"]
    node = ["class Node:", "    def __init__(self):", "        self.value = 0"]
    image_a, layout_a = render_screen(show, first_number=1)
    image_b, layout_b = render_screen(node, first_number=1)
    engine = LayoutOcr(layout_a)
    sink = make_sink(tmp_path, monkeypatch, engine, bundle=True, region=layout_a.region)

    sink.on_frame(frame(image_a, 0), local_source())
    engine.layout = layout_b
    sink.on_frame(frame(image_b, 1), local_source())
    engine.layout = layout_a
    sink.on_frame(frame(image_a, 2), local_source())
    sink.finish()

    files = sorted((tmp_path / "captured").iterdir())
    assert [p.name for p in files] == ["001_show.py"]
    assert files[0].read_text() == "\n".join(show) + "\n"


def test_a_jump_to_a_scrolled_file_opens_a_new_numbered_file(tmp_path, monkeypatch):
    """Ctrl+click into a library file: the gutter starts at 60, not at 1."""
    main = [
        "public class Main{",
        "    public static void main(String[] args) {",
        '        System.out.println("hi");',
        "    }",
        "}",
    ]
    lib = ["public synchronized E pop() {", "    return obj;", "}"]
    image_a, layout_a = render_screen(main, first_number=1)
    image_b, layout_b = render_screen(lib, first_number=60)
    engine = LayoutOcr(layout_a)
    sink = make_sink(tmp_path, monkeypatch, engine, bundle=True, region=layout_a.region)

    sink.on_frame(frame(image_a, 0), local_source())
    engine.layout = layout_b
    sink.on_frame(frame(image_b, 1), local_source())
    sink.on_frame(frame(image_b, 2), local_source())
    sink.finish()

    files = sorted((tmp_path / "captured").iterdir())
    assert [p.name for p in files] == ["001_Main.java", "002_code.java"]
    assert files[0].read_text() == "\n".join(main) + "\n"
    assert files[1].read_text() == "\n".join(lib) + "\n"


def test_going_back_to_the_first_file_does_not_open_a_third(tmp_path, monkeypatch):
    main = ["public class Main{", "    int x = 1;", "}"]
    lib = ["public synchronized E pop() {", "    return obj;", "}"]
    image_a, layout_a = render_screen(main, first_number=1)
    image_b, layout_b = render_screen(lib, first_number=60)
    engine = LayoutOcr(layout_a)
    sink = make_sink(tmp_path, monkeypatch, engine, bundle=True, region=layout_a.region)

    sink.on_frame(frame(image_a, 0), local_source())
    engine.layout = layout_b
    sink.on_frame(frame(image_b, 1), local_source())
    sink.on_frame(frame(image_b, 2), local_source())
    engine.layout = layout_a
    sink.on_frame(frame(image_a, 3), local_source())
    sink.on_frame(frame(image_a, 4), local_source())
    sink.finish()

    files = sorted((tmp_path / "captured").iterdir())
    assert [p.name for p in files] == ["001_Main.java", "002_code.java"]
    assert files[0].read_text() == "\n".join(main) + "\n"


class _TitleCardOcr(LayoutOcr):
    """Pretends every frame is two lines of title text, without line numbers."""

    def read(self, image: np.ndarray) -> list[OcrLine]:
        return [
            OcrLine("Thanks for watching", 0.9, (0, 0, 20, 12)),
            OcrLine("like and subscribe", 0.9, (0, 22, 20, 34)),
        ]


def test_intro_without_an_editor_is_skipped(tmp_path, monkeypatch):
    """The start of a video has no coding window: publish nothing, keep watching."""
    intro, intro_layout = render_screen([])
    sink = make_sink(tmp_path, monkeypatch, LayoutOcr(intro_layout))

    assert sink.on_frame(frame(intro, 0), local_source()) is True

    assert sink.region is None, "a screen without a gutter is not an editor"
    assert sink.stats.skipped == 1
    assert sink.stats.rewrites == 0
    assert not (tmp_path / "captured.py").exists()


def test_frame_that_loses_the_code_is_ignored(tmp_path, monkeypatch):
    """A title card over the editor must not overwrite good lines."""
    image, layout = render_screen(CODE[:6], first_number=18)
    sink = make_sink(tmp_path, monkeypatch, LayoutOcr(layout))
    sink.on_frame(frame(image, 0), local_source())
    before = (tmp_path / "captured.py").read_text()

    sink.engine = _TitleCardOcr(layout)
    sink.on_frame(frame(image, 1), local_source())

    assert (tmp_path / "captured.py").read_text() == before
    assert sink.stats.skipped >= 1


def with_popup(image: np.ndarray, layout) -> np.ndarray:
    """Paint a light hover hint over the middle of the editor."""
    from PIL import Image, ImageDraw

    picture = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(picture)
    x, y, w, h = layout.region
    box = (x + w // 5, y + h // 4, x + int(w * 0.9), y + int(h * 0.85))
    draw.rectangle(box, fill=(243, 243, 243), outline=(150, 150, 150))
    draw.text((box[0] + 12, box[1] + 12), "Prints the values to a stream", fill=(40, 40, 40))
    draw.text((box[0] + 12, box[1] + 32), "sep: str | None", fill=(40, 40, 40))
    return np.asarray(picture)


def test_a_popup_over_the_code_is_not_read(tmp_path, monkeypatch):
    """A hover hint or autocomplete list is not code: its text never lands in the file."""
    image, layout = render_screen(CODE[:6], first_number=18)
    sink = make_sink(tmp_path, monkeypatch, LayoutOcr(layout), region=layout.region)

    sink.on_frame(frame(image, 0), local_source())
    good = (tmp_path / "captured.py").read_text()
    assert sink.stats.popups == 0

    sink.on_frame(frame(with_popup(image, layout), 1), local_source())
    assert (tmp_path / "captured.py").read_text() == good
    assert sink.stats.popups == 1


def test_a_frame_whose_numbers_do_not_line_up_is_not_appended(tmp_path, monkeypatch):
    """Bad geometry must not become a second copy of the file."""
    image, layout = render_screen(CODE[:6], first_number=18)
    sink = make_sink(tmp_path, monkeypatch, LayoutOcr(layout), region=layout.region)

    sink.on_frame(frame(image, 0), local_source())
    good = (tmp_path / "captured.py").read_text()

    monkeypatch.setattr(
        codepipeline, "read_numbers", lambda rows, scale=1.0: [(5.0, 800), (6.0, 801)]
    )
    sink.on_frame(frame(image, 1), local_source())

    assert (tmp_path / "captured.py").read_text() == good
    assert sink.stats.skipped >= 1


@pytest.mark.parametrize("mode", ["auto", "off"])
def test_empty_region_never_crashes(tmp_path, monkeypatch, mode):
    blank = np.full((300, 400, 3), 20, dtype=np.uint8)
    sink = make_sink(
        tmp_path,
        monkeypatch,
        LayoutOcr(render_screen(["x = 1"])[1]),
        region=(0, 0, 400, 300),
        line_numbers=mode,
    )
    assert sink.on_frame(frame(blank), local_source()) is True

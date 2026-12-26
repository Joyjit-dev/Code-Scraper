"""Finding the editor pane in a tutorial screen (needs the real OCR model)."""

from __future__ import annotations

import pytest

from screenfix import render_screen

pytest.importorskip("rapidocr_onnxruntime")

from ytframe_ocr.coderegion import (  # noqa: E402
    detect_editor_region,
    region_from_fractions,
    text_blocks,
    text_mask,
)
from ytframe_ocr.ocr import create_engine  # noqa: E402

CODE = [
    "print(users)",
    "",
    'del users["chirag@gmail.com"]',
    "print(users.keys())",
    "print(users.values())",
    "print(users.items())",
]


@pytest.fixture(scope="module")
def engine():
    try:
        return create_engine("rapidocr")
    except Exception as exc:  # pragma: no cover - depends on the host
        pytest.skip(f"rapidocr unavailable: {exc}")


def test_text_mask_marks_glyphs_not_background():
    image, _ = render_screen(CODE)
    mask = text_mask(image)
    assert mask.sum() > 1000
    assert mask.mean() < 0.2  # nothing like "everything is text"


def test_blocks_find_the_editor_and_the_terminal():
    image, _ = render_screen(CODE)
    blocks = text_blocks(image)
    assert len(blocks) >= 2
    assert max(block.rows for block in blocks) >= 4


def test_detects_the_editor_not_the_terminal_or_the_webcam(engine):
    image, layout = render_screen(CODE, first_number=18)
    region = detect_editor_region(image, ocr=engine)

    assert region is not None
    assert region.has_gutter, "the editor's line numbers should confirm the choice"
    assert region.y < 400, "the editor is above the terminal"
    assert region.y + region.h <= 470, "the terminal panel must not be included"
    assert region.x < layout.code_x, "the gutter is part of the region"
    assert region.x + region.w < 1000, "the webcam bubble must not be included"
    # the region is deliberately padded beyond the text bbox
    assert abs(region.x - layout.region[0]) <= 60


def test_require_gutter_skips_screens_without_an_editor(engine):
    """An intro or a title card must read as "no editor", not as a region."""
    intro, _intro_layout = render_screen([])
    assert detect_editor_region(intro, ocr=engine, require_gutter=True) is None
    # ... and the editor is accepted as soon as it is on screen.
    image, _layout = render_screen(CODE, first_number=18)
    region = detect_editor_region(image, ocr=engine, require_gutter=True)
    assert region is not None and region.has_gutter


def test_without_ocr_it_still_returns_a_region():
    image, _ = render_screen(CODE)
    region = detect_editor_region(image)
    assert region is not None
    assert region.w > 100 and region.h > 40


def test_region_from_fractions_handles_edge_cases():
    assert region_from_fractions((0.25, 0.1, 0.5, 0.5), 1280, 720) == (320, 72, 640, 360)
    x, y, w, h = region_from_fractions((0.9, 0.9, 0.5, 0.5), 1280, 720)
    assert x + w <= 1280 and y + h <= 720

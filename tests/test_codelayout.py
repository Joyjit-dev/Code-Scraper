"""Layout rules: rows, gutter numbers, character width, indentation."""

from __future__ import annotations

import numpy as np

from ytframe_ocr.codelayout import (
    assemble_row,
    consecutive_run,
    estimate_char_width,
    find_column_gap,
    group_rows,
    leading_number,
    read_numbers,
)
from ytframe_ocr.ocr.base import OcrLine


def box(text: str, x: float, y: float, char_w: float = 12.0, height: float = 18.0, conf: float = 0.9):
    return OcrLine(text, conf, (x, y, x + char_w * len(text), y + height))


def test_group_rows_joins_tokens_on_the_same_line():
    lines = [
        box("print", 10, 0),
        box("(users)", 70, 1),
        box("next = 1", 10, 30),
    ]
    rows = group_rows(lines)
    assert [row.text for row in rows] == ["print (users)", "next = 1"]


def test_leading_number_accepts_gutter_and_merged_boxes():
    assert leading_number("18") == 18
    assert leading_number(" 20 del users") == 20
    assert leading_number("print(users)") is None
    assert leading_number("dict_keys(['a'])") is None


def test_consecutive_run_drops_a_broken_gutter_value():
    found = [(0.0, 18), (30.0, 19), (60.0, 77), (90.0, 21), (120.0, 22)]
    assert [n for _, n in consecutive_run(found)] == [18, 19]


def test_read_numbers_undoes_upscaling():
    rows = group_rows([box("4", 0, 0), box("5", 0, 60)], tolerance=5)
    # rows were OCR'd from a 3x upscaled strip
    numbers = read_numbers(rows, scale=3)
    assert [n for _, n in numbers] == [4, 5]
    assert numbers[0][0] < numbers[1][0]


def test_estimate_char_width_is_monospace_aware():
    rows = group_rows(
        [
            box("print(users)", 0, 0),
            box("del users['x']", 0, 30),
            box("print(users.keys())", 0, 60),
        ]
    )
    assert 11.0 <= estimate_char_width(rows) <= 13.0


def test_assemble_row_recovers_indentation_and_spacing():
    tokens = [box("print", 48, 0), box("(users)", 108, 0)]
    # character column 0 is at x=0, so 48px = 4 characters in
    assert assemble_row(tokens, char_w=12.0, origin_x=0.0) == "    print(users)"


def test_assemble_row_keeps_a_real_space_between_words():
    tokens = [box("del", 0, 0), box("users", 48, 0)]
    assert assemble_row(tokens, char_w=12.0) == "del users"


def test_assemble_row_joins_split_words_without_a_space():
    tokens = [box("pri", 0, 0), box("nt(x)", 36, 0)]
    assert assemble_row(tokens, char_w=12.0) == "print(x)"


def test_find_column_gap_locates_the_space_before_the_code():
    mask = np.zeros((60, 200), dtype=bool)
    mask[:, 10:60] = True  # gutter digits
    mask[:, 90:180] = True  # code
    gap = find_column_gap(mask, max_x=120)
    assert gap is not None
    assert gap[0] >= 60 and gap[1] <= 90


def test_find_column_gap_returns_none_without_two_text_areas():
    mask = np.zeros((60, 200), dtype=bool)
    mask[:, 10:180] = True
    assert find_column_gap(mask, max_x=120) is None


def test_indentation_is_snapped_to_four_spaces_when_the_measurement_is_off():
    from ytframe_ocr.codelayout import assemble_row
    from ytframe_ocr.ocr.base import OcrLine

    def row(x0: float) -> str:
        token = OcrLine("print(x)", 0.9, (x0, 0.0, x0 + 60.0, 12.0))
        return assemble_row([token], char_w=10.0, snap_indent=4)

    assert row(0.0) == "print(x)"
    assert row(30.0) == "    print(x)"  # 3 characters measured for a 4-space indent
    assert row(25.0) == "  print(x)"  # too far from 4: left as read

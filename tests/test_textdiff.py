import pytest

from ytframe_ocr.textdiff import clean_lines, compare_key, normalize, same_text


def test_normalize_collapses_whitespace():
    assert normalize("  Hello\n\n  world\t! ") == "Hello world !"


def test_compare_key_ignores_case_and_punctuation():
    assert compare_key("Hello, WORLD!") == compare_key("hello world")


def test_exact_repeats_are_duplicates():
    assert same_text("Breaking news now", "Breaking news now")
    assert same_text("Breaking news now", "  breaking   NEWS now ", 1.0)


def test_different_text_is_not_duplicate():
    assert not same_text("Breaking news now", "Markets close higher")


def test_near_identical_noise_is_duplicate_but_exact_threshold_is_not():
    a, b = "The quick brown fox jumps", "The quick brown f0x jumps"
    assert same_text(a, b, 0.85)
    assert not same_text(a, b, 1.0)


def test_threshold_out_of_range_is_rejected():
    with pytest.raises(ValueError):
        same_text("a", "b", 0)
    with pytest.raises(ValueError):
        same_text("a", "b", 1.5)


def test_blank_text_only_matches_blank_text():
    assert not same_text("", "caption")
    assert same_text("", "")


def test_clean_lines_drops_blanks_and_intra_frame_repeats():
    assert clean_lines(["", "  ", "LIVE", "live", "score 1-0"]) == "LIVE score 1-0"

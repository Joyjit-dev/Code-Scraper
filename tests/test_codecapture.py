"""Voting across frames, document rendering, file writing."""

from __future__ import annotations

from ytframe_ocr.codecapture import (
    CodeBundle,
    CodeDocument,
    CodeFileWriter,
    align_offset,
    tidy_spacing,
)


def test_repeated_clean_reads_win_over_a_single_noisy_one():
    doc = CodeDocument(decay=0.6)
    doc.observe(1, "print(users)", 0.95)
    doc.observe(1, "pr1nt(users)", 0.4)  # one bad read of the same line
    doc.observe(1, "print(users)", 0.95)
    assert doc.render() == "print(users)\n"


def test_decay_lets_a_line_being_typed_settle_on_its_final_text():
    doc = CodeDocument(decay=0.4)
    doc.observe(1, "print(users", 0.9)
    doc.observe(1, "print(users", 0.9)
    doc.observe(1, "print(users)", 0.9)
    doc.observe(1, "print(users)", 0.9)
    assert doc.render() == "print(users)\n"


def test_blank_lines_are_filled_between_known_line_numbers():
    doc = CodeDocument()
    doc.observe(18, "a = 1", 0.9)
    doc.observe(21, "b = 2", 0.9)
    assert doc.render() == "a = 1\n\n\nb = 2\n"
    assert doc.summary()["unseen"] == 2


def test_min_confidence_blocks_unreadable_lines():
    doc = CodeDocument(min_confidence=0.6)
    assert doc.observe(1, "garbage", 0.2) is False
    assert doc.render() == ""


def test_align_offset_places_a_scrolled_block():
    known = ["a = 1", "b = 2", "c = 3", "d = 4"]
    assert align_offset(["c = 3", "d = 4", "e = 5"], known) == 3


def test_align_offset_appends_truly_new_content():
    known = ["a = 1", "b = 2"]
    assert align_offset(["totally = different"], known) == 3


def test_tidy_spacing_only_touches_code_outside_strings_and_comments():
    assert tidy_spacing("print(users )") == "print(users)"
    assert tidy_spacing("total = items[0 ]") == "total = items[0]"
    assert tidy_spacing('text = "a ) b"') == 'text = "a ) b"'
    assert tidy_spacing("value = 1  # note )") == "value = 1  # note )"
    assert tidy_spacing("print('a', 'b')") == "print('a', 'b')"


def test_votes_prefer_the_clean_reading_over_a_space_noise_reading():
    doc = CodeDocument(decay=0.6)
    for _ in range(3):
        doc.observe(1, "print(users.keys() )", 0.95)
    assert doc.render() == "print(users.keys())\n"


def test_bundle_writes_a_numbered_file_with_the_sniffed_extension(tmp_path):
    bundle = CodeBundle(tmp_path)
    part = bundle.find_or_add([])
    path = bundle.write(part, "users = {}\nprint(users)\n")
    assert path is not None and path.name == "001_code.py"
    assert path.read_text() == "users = {}\nprint(users)\n"
    # the file is one file, not blanked-away junk
    assert bundle.write(part, "users = {}\nprint(users)\n") is None


def test_bundle_gives_each_editor_tab_its_own_number(tmp_path):
    bundle = CodeBundle(tmp_path)
    first = bundle.find_or_add([(1, "users = {}"), (2, "print(users)")])
    second = bundle.find_or_add([(1, "class Node:"), (2, "    def __init__(self):")])
    assert (first.number, second.number) == (1, 2)

    bundle.write(first, "users = {}\nprint(users)\n")
    bundle.write(second, "class Node:\n    def __init__(self):\n")
    assert [p.name for p in sorted(tmp_path.iterdir())] == ["001_code.py", "002_node.py"]


def test_bundle_reuses_a_part_when_the_same_file_is_shown_again(tmp_path):
    bundle = CodeBundle(tmp_path)
    first = bundle.find_or_add([])
    first.doc.observe(1, "users = {}", 0.9)
    first.doc.observe(2, "print(users)", 0.9)

    other = bundle.find_or_add([(1, "class Node:"), (2, "    def __init__(self):")])
    assert other.number == 2

    again = bundle.find_or_add([(1, "users = {}"), (2, "print(users)")])
    assert again is first


def test_bundle_renames_the_file_when_the_name_becomes_clear(tmp_path):
    bundle = CodeBundle(tmp_path)
    part = bundle.find_or_add([])
    old = bundle.write(part, "x = 1\n")
    assert old is not None and old.name == "001_code.txt"

    new = bundle.write(part, "x = 1\ndef find(names):\n    return names\n")
    assert new is not None and new.name == "001_find.py"
    assert not old.exists()
    assert [p.name for p in tmp_path.iterdir()] == ["001_find.py"]


def test_bundle_blanks_junk_lines_without_moving_the_code(tmp_path):
    bundle = CodeBundle(tmp_path)
    part = bundle.find_or_add([])
    path = bundle.write(part, "a = 1\n5555\nb = 2\n")
    assert path is not None
    assert path.read_text() == "a = 1\n\nb = 2\n"


def test_writer_rewrites_atomically_and_only_on_change(tmp_path):
    target = tmp_path / "gone.py"
    writer = CodeFileWriter(target)
    assert writer.write("a = 1\n") is True
    assert target.read_text() == "a = 1\n"
    assert writer.write("a = 1\n") is False
    assert writer.write("a = 2\n") is True
    assert target.read_text() == "a = 2\n"  # replaced, never appended
    assert writer.writes == 2
    assert list(tmp_path.iterdir()) == [target]  # no temp files left behind

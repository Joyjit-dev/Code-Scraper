"""Hard-coded clean-up: junk lines, language sniffing, file names."""

from __future__ import annotations

from ytframe_ocr.codeclean import (
    clean_text,
    file_name,
    is_junk_line,
    name_hint,
    pick_language,
)

PYTHON = """users = {}

users["ravi@gmail.com"] = "Ravi Sharma"
print(users)
del users["chirag@gmail.com"]
print(users.keys())
"""

JAVA = """public class Main {
    public static void main(String[] args) {
        System.out.println("hi");
    }
}
"""

C = """#include <stdio.h>

int main(void) {
    printf("hi");
    return 0;
}
"""


def test_language_is_sniffed_from_the_code_itself():
    assert pick_language(PYTHON) == "py"
    assert pick_language(JAVA) == "java"
    assert pick_language(C) == "c"
    assert pick_language("console.log(value);\n") == "js"
    assert pick_language("chatter from a slide\n") == "txt"


def test_file_name_is_numbered_and_named_after_the_first_definition():
    assert file_name(1, PYTHON) == "001_code.py"
    assert file_name(2, "def find(names, target):\n    return -1\n") == "002_find.py"
    node = "class Node:\n    def __init__(self):\n        self.value = 0\n"
    assert file_name(3, node) == "003_node.py"
    assert file_name(4, PYTHON, ext="txt") == "004_code.txt"


def test_a_java_class_name_keeps_its_case_and_can_lose_the_number():
    text = "public class Main{\n    public static void main(String[] args) {\n"
    assert file_name(1, text) == "001_Main.java"
    assert file_name(1, text, numbered=False) == "Main.java"
    assert pick_language(text) == "java"


def test_brand_and_game_labels_are_junk_but_code_is_not():
    for label in ("ESRB", "PS4", "M", "LZMAKE", "TEEN"):
        assert is_junk_line(label), label
    for line in ("    }", "E obj;", "int len = size();", "SUPER_KEY = 1"):
        assert not is_junk_line(line), line


def test_name_hint_falls_back_when_nothing_is_defined():
    assert name_hint("x = 1\n") == "code"
    assert name_hint("") == "code"


def test_screen_chrome_is_junk():
    assert is_junk_line("5555")
    assert is_junk_line("35455")
    assert is_junk_line("iiisiisisi")
    assert is_junk_line("Extension:Beardded Theme o_of_1.py X")
    assert is_junk_line("o_logarithm.py-Complexity Analysisis")
    assert is_junk_line("|Click and drag, releasewhen you'refinished")
    assert is_junk_line("Thanks for watching, like and subscribe")
    assert is_junk_line("a b c d e")


def test_real_code_is_not_junk():
    for line in PYTHON.splitlines() + JAVA.splitlines() + C.splitlines():
        assert not is_junk_line(line), line
    assert not is_junk_line('users["ravi@gmail.com"] = "Ravi Sharma"')
    assert not is_junk_line("        self.value = 0")
    assert not is_junk_line("# return the middle index")
    assert not is_junk_line("print(users)")


def test_clean_text_blanks_junk_but_keeps_the_line_numbers():
    text = "a = 1\n5555\nb = 2\n"
    assert clean_text(text) == "a = 1\n\nb = 2\n"


def test_clean_text_normalises_tabs_and_trims_the_tail():
    assert clean_text("\tif x:\n\t\tpass\n\n\n\n") == "    if x:\n        pass\n"
    assert clean_text("") == ""


def test_clean_text_turns_the_screenshot_mess_into_code():
    captured = "\n".join(
        [
            "users = {}",
            "5555",
            'users["ravi@gmail.com"] = "Ravi Sharma"',
            "Extension:Beardded Theme o_of_1.py X",
            "print(users)",
            "|Click and drag, releasewhen you'refinished",
        ]
    )
    assert clean_text(captured + "\n") == (
        "users = {}\n\n"
        'users["ravi@gmail.com"] = "Ravi Sharma"\n\n'
        "print(users)\n"
    )

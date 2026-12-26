"""Repair pass: put back the punctuation OCR drops, change no word."""

from __future__ import annotations

import pytest

from ytframe_ocr.coderepair import repair_code

JAVA_MESS = """import java.util.Stack

public class Main{

public static void main(String[] args) {
System.out.println("hi")
stack.push("Minecraft")
stack.pop();[
}
"""

JAVA_FIXED = """import java.util.Stack;

public class Main{

    public static void main(String[] args) {
        System.out.println("hi");
        stack.push("Minecraft");
        stack.pop();
    }
}
"""


def test_missing_semicolons_quotes_strays_and_indentation_are_put_back():
    text, report = repair_code(JAVA_MESS)
    assert text == JAVA_FIXED
    assert report.semicolons == 3
    assert report.strays == 1
    assert report.indented == 1


def test_a_string_that_lost_its_closing_quote_is_closed():
    text, report = repair_code('users["ravi@gmail.com"] = "Ravi Sharma\n', ext="java")
    assert text == 'users["ravi@gmail.com"] = "Ravi Sharma";\n'
    assert report.quotes == 1


def test_a_class_that_lost_its_last_brace_is_closed():
    text, report = repair_code("public class Main {\n    int x = 1;\n")
    assert text == "public class Main {\n    int x = 1;\n}\n"
    assert report.braces == 1


def test_a_method_signature_without_a_body_is_not_given_a_semicolon():
    text, _ = repair_code("public class Main {\n    public static void main(String[] args)\n}\n")
    assert "String[] args);" not in text


def test_control_headers_and_comments_are_left_alone():
    text, _ = repair_code("    if (x) {\n    // a note\n    }\n")
    assert text == "    if (x) {\n    // a note\n    }\n"


def test_full_width_and_javadoc_glyphs_are_normalised():
    text, report = repair_code("    （x）＝1\n    水 A note\n", ext="java")
    assert "(x)=1;" in text
    assert "* A note" in text
    assert report.tokens == 2


def test_python_keeps_its_structure_but_gets_its_lost_quote_back():
    text, report = repair_code('users["ravi@gmail.com"] = "Ravi Sharma\n', ext="py")
    assert text == 'users["ravi@gmail.com"] = "Ravi Sharma"\n'
    assert report.quotes == 1
    assert report.semicolons == 0


def test_a_docstring_delimiter_is_not_a_lost_quote():
    text, report = repair_code('    """Summary.\n    return 0\n')
    assert text == '    """Summary.\n    return 0\n'
    assert report.quotes == 0


def test_python_is_not_touched():
    code = "def show(users):\n    for key in users:\n        print(key)\n"
    text, report = repair_code(code)
    assert text == code
    assert report.total() == 0


def test_repair_is_idempotent():
    once, _ = repair_code(JAVA_MESS)
    twice, report = repair_code(once)
    assert twice == once
    assert report.total() == 0


def test_words_and_symbols_from_the_real_capture_are_put_back():
    mess = 'priny("hi")\nprint("bye")\nmenu ={\ndiscount = total*o.10\n'
    text, _ = repair_code(mess)
    assert text == 'print("hi")\nprint("bye")\nmenu ={\ndiscount = total*0.10\n'


@pytest.mark.parametrize("line", ['stack.push("Minecraft")', "int x = 1", "import java.util.Stack"])
def test_c_like_statements_get_a_semicolon(line):
    text, _ = repair_code(f"{line}\n", ext="java")
    assert text == f"{line};\n"

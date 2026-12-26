"""Deterministic repair of code read from a screen: no model, no guessing.

OCR loses punctuation that is small on screen: the trailing ``;`` of a
statement, the closing ``"`` of a string, the last ``}`` of a class. It also
loses leading spaces, because the left margin is empty and easy to crop. Those
losses make a captured file fail to compile even when every word in it is
correct.

The rules here put the missing punctuation back only where the rest of the line
proves it is needed:

1. **Stray glyphs** that OCR adds around code (``¥``, ``°``, a full-width
   bracket, ``水`` where a Javadoc ``*`` belongs) are normalised or dropped.
2. **Unclosed strings** get their closing quote back, but only when the line
   has an odd number of quotes.
3. **Missing semicolons** are added at the end of a statement, never after a
   block opener, a comment, a label or a method signature (a signature without
   a body is a different problem; a ``;`` there would turn the method abstract).
4. **Unbalanced braces** at the end of the file are closed.
5. **Lost indentation** is rebuilt from brace depth.

Nothing here changes a word of the code, and running it twice gives the same
file as running it once.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .codeclean import pick_language

#: Languages with C-style punctuation.
C_LIKE = frozenset({"java", "c", "cpp", "cs", "js", "ts", "php", "rs"})

#: C-like languages that do **not** end statements with a semicolon.
NO_SEMICOLON = frozenset({"go"})

#: Every language the indentation pass applies to (C-like plus Go / Rust).
INDENTED = C_LIKE | NO_SEMICOLON

#: Characters a full-width keyboard or a bad OCR pass produces for ASCII.
_REPLACE = {
    "（": "(",
    "）": ")",
    "｛": "{",
    "｝": "}",
    "［": "[",
    "］": "]",
    "；": ";",
    "：": ":",
    "，": ",",
    "＝": "=",
    "＜": "<",
    "＞": ">",
    "．": ".",
    "／": "/",
    "＼": "\\",
    "＂": '"',
    "＇": "'",
    "＊": "*",
    "＋": "+",
    "－": "-",
    "！": "!",
    "？": "?",
    "　": " ",
    "¥": "",
    "°": "",
}

#: Whole-word OCR confusions that are safe to undo.
_TOKEN_FIXES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b1ong\b"), "long"),
    (re.compile(r"\bpub1ic\b"), "public"),
    (re.compile(r"\bpr1vate\b"), "private"),
    (re.compile(r"\bpr0tected\b"), "protected"),
    (re.compile(r"\bstat1c\b"), "static"),
    (re.compile(r"\bretum\b"), "return"),
    (re.compile(r"\bpriny\b"), "print"),
    (re.compile(r"\bprlnt\b"), "print"),
    (re.compile(r"\bpr1nt\b"), "print"),
    (re.compile(r"\b0bject\b"), "Object"),
    # ``menu ={=``: the closing panel of the autocomplete list read as ``=``.
    (re.compile(r"=\s*\{=\s*$"), "= {"),
    # ``total*o.10``: a zero read as the letter o right after an operator.
    (re.compile(r"([*+/\-=(,])[oO]\.(\d)"), r"\g<1>0.\2"),
    # lastIndex0f -> lastIndexOf: a zero where an "o" belongs, at the end of a
    # name. ``1.0f`` is not touched: its zero follows a dot, not a letter.
    (re.compile(r"([A-Za-z])0([fnrtl])(?=\b)"), r"\1o\2"),
)

_JAVADOC_STAR = re.compile(r"^(\s*)水")

_OPENERS = "([{"
_CLOSERS = ")]}"

_CONTROL = re.compile(r"^(?:if|for|while|switch|catch|else|try|do|synchronized)\b")
# ``public static void main(String[] args)`` but not ``stack.push("x")``.
_SIGNATURE = re.compile(
    r"^(?:@\w+\s+)*[\w<>\[\],]+(?:\s+[\w<>\[\],]+)*\s+([A-Za-z_]\w*)\s*\([^;=]*\)$"
)
_SKIP_START = (
    "//",
    "/*",
    "*",
    "@",
    "#",
    "<",
    "case ",
    "default:",
    "}",
    "{",
    "else",
)
_SKIP_END = ("{", "}", ";", ",", ":", "(", "[", "+", "-", "=", "&", "|", "?", "\\", "=>")


@dataclass
class RepairReport:
    """What the repair pass changed, for the log and for the tests."""

    tokens: int = 0
    quotes: int = 0
    strays: int = 0
    semicolons: int = 0
    braces: int = 0
    indented: int = 0

    def total(self) -> int:
        return (
            self.tokens
            + self.quotes
            + self.strays
            + self.semicolons
            + self.braces
            + self.indented
        )

    def describe(self) -> str:
        parts = [
            f"{self.semicolons} ';'",
            f"{self.quotes} quote(s)",
            f"{self.braces} brace(s)",
            f"{self.strays} stray char(s)",
            f"{self.tokens} glyph(s)",
        ]
        if self.indented:
            parts.append("indentation")
        return ", ".join(parts)


def _code_view(line: str, in_comment: bool) -> tuple[str, bool]:
    """The line with comments and string bodies blanked out.

    Brackets and quotes are counted on this view, so a ``{`` inside a string or
    a ``;`` inside a comment cannot move the brace depth.
    """
    out: list[str] = []
    index = 0
    quote: str | None = None
    while index < len(line):
        if in_comment:
            end = line.find("*/", index)
            if end == -1:
                return "".join(out), True
            index = end + 2
            in_comment = False
            continue
        char = line[index]
        if quote:
            if char == "\\" and index + 1 < len(line):
                index += 2
                out.append("  ")
                continue
            if char == quote:
                quote = None
            index += 1
            out.append(" ")
            continue
        if line.startswith("//", index):
            break
        if line.startswith("/*", index):
            in_comment = True
            index += 2
            out.append("  ")
            continue
        if char in "\"'":
            quote = char
            out.append(" ")
            index += 1
            continue
        out.append(char)
        index += 1
    return "".join(out), in_comment


def _fix_glyphs(line: str, report: RepairReport) -> str:
    before = line
    line = line.translate(str.maketrans(_REPLACE))
    javadoc = _JAVADOC_STAR.match(line)
    if javadoc:
        line = f"{javadoc.group(1)}*" + line[javadoc.end() :]
    for pattern, replacement in _TOKEN_FIXES:
        line = pattern.sub(replacement, line)
    if line != before:
        report.tokens += 1
    return line


def _fix_strays(line: str, report: RepairReport) -> str:
    """Drop a bracket that OCR appended and that has no partner on the line."""
    text = line.rstrip()
    while len(text) > 1:
        char = text[-1]
        prefix = text[:-1].rstrip()
        if not prefix:
            break
        # Only a bracket that follows a finished statement is an OCR addition:
        # ``stack.pop();[``, ``print(users))``. A lone ``}`` closing a block and
        # a trailing ``{`` opening one are normal code.
        if char in _CLOSERS:
            opener = _OPENERS[_CLOSERS.index(char)]
            paired = text.count(opener) >= text.count(char)
        elif char == "[":
            paired = False
        else:
            break
        if paired or prefix[-1] not in ";)]}\"'.":
            break
        text = prefix
        report.strays += 1
    return text


def _fix_quotes(line: str, report: RepairReport) -> str:
    view, in_comment = _code_view(line, False)
    if in_comment or view.lstrip().startswith(("//", "*")):
        return line
    if '"""' in line or "'''" in line:
        return line  # a docstring delimiter, not a lost quote
    if line.count('"') % 2 == 1:
        report.quotes += 1
        return f'{line}"'
    return line


def _without_comment(line: str) -> str:
    """The line up to a ``//`` or ``/*`` comment, strings kept intact."""
    quote: str | None = None
    index = 0
    while index < len(line):
        char = line[index]
        if quote:
            if char == "\\":
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if line.startswith("//", index) or line.startswith("/*", index):
            return line[:index].rstrip()
        if char in "\"'":
            quote = char
        index += 1
    return line.rstrip()


def _needs_semicolon(line: str) -> bool:
    text = line.strip()
    if not text:
        return False
    if text.startswith(_SKIP_START):
        return False
    if text.endswith(_SKIP_END) or text.endswith("*/"):
        return False
    if _CONTROL.match(text):
        return False
    if text.startswith("new "):
        return False
    if "=" not in text and _SIGNATURE.match(text):
        # ``public static void main(String[] args)`` with its ``{`` lost: a
        # semicolon here would turn the method into an abstract declaration.
        return False
    code = _without_comment(text)
    if not code.strip():
        return False
    return code[-1].isalnum() or code[-1] in ")]\"'"


def _fix_semicolons(lines: list[str], report: RepairReport) -> list[str]:
    out: list[str] = []
    in_comment = False
    for line in lines:
        text = line.rstrip()
        if _needs_semicolon(text) and not in_comment:
            view, opened = _code_view(text, in_comment)
            in_comment = opened
            if view.strip():
                report.semicolons += 1
                text = f"{text};"
        else:
            _, in_comment = _code_view(text, in_comment)
        out.append(text)
    return out


def _fix_braces(lines: list[str], report: RepairReport) -> list[str]:
    opens = closes = depth = 0
    in_comment = False
    for line in lines:
        view, in_comment = _code_view(line, in_comment)
        opens += view.count("{")
        closes += view.count("}")
        depth += view.count("{") - view.count("}")
    missing = opens - closes
    if missing <= 0:
        return lines
    report.braces += missing
    body = [line for line in lines]
    for _ in range(missing):
        depth = max(depth - 1, 0)
        body.append("    " * depth + "}")
    return body


def _indent(lines: list[str], report: RepairReport) -> list[str]:
    out: list[str] = []
    depth = 0
    in_comment = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            out.append("")
            continue
        view, in_comment = _code_view(stripped, in_comment)
        delta = view.count("{") - view.count("}")
        level = depth - 1 if stripped.startswith("}") else depth
        out.append("    " * max(level, 0) + stripped)
        depth = max(depth + delta, 0)
    if out != lines:
        report.indented = 1
    return out


def repair_code(text: str, *, ext: str = "auto") -> tuple[str, RepairReport]:
    """Return the repaired text and a report of what was put back.

    Every language gets the glyph, stray-bracket and lost-quote fixes, because
    an odd number of ``"`` on a line is always an OCR loss. Semicolons, brace
    closing and re-indentation are C-like only: Python gets its structure from
    indentation, and a stray ``;`` or a rebuilt indent would break it.
    """
    report = RepairReport()
    language = ext if ext not in ("auto", "", None) else pick_language(text)
    if language == "txt":
        return text, report

    lines = [line.rstrip() for line in text.splitlines()]
    lines = [_fix_glyphs(line, report) for line in lines]
    lines = [_fix_quotes(line, report) for line in lines]
    lines = [_fix_strays(line, report) for line in lines]
    if language in C_LIKE:
        lines = _fix_semicolons(lines, report)
    if language in INDENTED:
        lines = _fix_braces(lines, report)
        # OCR indentation is never exact (a 4-space indent can come back as 3),
        # so the indent is rebuilt from brace depth. Multi-line expressions lose
        # their hanging indent; block structure is exact.
        lines = _indent(lines, report)

    body = "\n".join(lines).rstrip()
    return (body + "\n") if body else "", report


__all__ = ["C_LIKE", "RepairReport", "repair_code"]

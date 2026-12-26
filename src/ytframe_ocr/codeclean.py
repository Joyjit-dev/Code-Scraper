"""Hard-coded clean-up of the captured code: no model, no download.

Three jobs, all plain pattern rules:

1. **Drop junk lines.** OCR of a screen recording also picks up the bits of the
   window around the code: the tab bar, a breadcrumb ("``o_logarithm.py -
   Complexity Analysis``"), an editor banner, a title card, a stray run of keys
   (``5555``). Those lines are blanked, so the file keeps the video's line
   numbering but stops being full of noise.
2. **Sniff the language** from the code itself, so the captured file gets a
   ``.py`` / ``.c`` / ``.java`` / ... extension without the user telling us.
3. **Name the file** after the first function or class it defines, so a
   numbered capture folder is readable at a glance.

Nothing here guesses characters: a junk line is removed whole, a clean line is
never rewritten.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

# -- language sniffing --------------------------------------------------------

#: extension -> (pattern, weight). A pattern that shows up three times counts
#: three times, so one lucky match cannot decide the language on its own.
SIGNATURES: dict[str, tuple[tuple[str, float], ...]] = {
    "py": (
        (r"^\s*(?:async\s+)?def\s+\w+\s*\(", 3.0),
        (r"^\s*class\s+\w+.*:\s*$", 2.0),
        (r"^\s*(?:from\s+\w+\s+)?import\s+\w+", 2.0),
        (r"\bprint\(", 3.0),
        (r"^\s*elif\b", 2.0),
        (r"\bself\b", 1.5),
        (r"__\w+__", 2.5),
        (r"\bdict_(?:keys|values|items)\(", 3.0),
        (r"^\s*#", 0.5),
    ),
    "java": (
        (r"\bpublic\s+(?:static\s+)?(?:void|class|int|String|boolean)\b", 3.0),
        (r"\bpublic\s+(?:synchronized\s+|static\s+|final\s+)*[\w<>\[\]]+\s+\w+\s*\(", 3.0),
        (r"System\.out\.print", 3.0),
        (r"^\s*import\s+java\.", 3.0),
        (r"^\s*package\s+\w+;", 3.0),
        (r"\bString\[\]", 2.0),
        (r"\bprivate\s+\w+", 1.5),
    ),
    "c": (
        (r"#include\s*<", 2.5),
        (r"\bprintf\(", 2.5),
        (r"\bscanf\(", 2.5),
        (r"\bint\s+main\s*\(", 3.0),
        (r"\bstruct\s+\w+\s*\{", 2.0),
    ),
    "cpp": (
        (r"#include\s*<iostream>", 5.0),
        (r"\busing\s+namespace\s+std\b", 5.0),
        (r"\bstd::", 3.0),
        (r"\bcout\s*<<", 3.0),
        (r"\bcin\s*>>", 3.0),
    ),
    "js": (
        (r"\bconsole\.log\(", 3.0),
        (r"\bconst\s+\w+\s*=", 1.5),
        (r"\blet\s+\w+\s*=", 1.5),
        (r"=>", 2.0),
        (r"\bfunction\s+\w+\s*\(", 2.0),
        (r"\bdocument\.\w+", 2.0),
    ),
    "ts": (
        (r":\s*(?:string|number|boolean)\b", 2.5),
        (r"\binterface\s+\w+\s*\{", 3.0),
        (r"\btype\s+\w+\s*=", 1.5),
    ),
    "go": (
        (r"^\s*package\s+\w+\s*$", 3.0),
        (r"\bfunc\s+\w+\s*\(", 3.0),
        (r"\bfmt\.Print", 3.0),
        (r":=", 2.0),
    ),
    "cs": (
        (r"^\s*using\s+System", 3.0),
        (r"\bnamespace\s+\w+", 3.0),
        (r"Console\.WriteLine", 3.0),
    ),
    "rs": (
        (r"\bfn\s+\w+\s*\(", 3.0),
        (r"\blet\s+mut\b", 3.0),
        (r"\bprintln!\(", 3.0),
    ),
    "rb": (
        (r"\bputs\s+", 2.5),
        (r"^\s*end\s*$", 1.5),
        (r"^\s*def\s+\w+", 1.0),
    ),
    "php": (
        (r"<\?php", 5.0),
        (r"\$\w+\s*=", 1.5),
    ),
    "html": (
        (r"<(?:html|head|body|div|span|script)\b", 3.0),
        (r"</\w+>", 1.5),
    ),
    "css": (
        (r"^[.#]?[\w-]+\s*\{", 1.5),
        (r"\b(?:color|margin|padding|display)\s*:", 2.0),
    ),
    "sql": (
        (r"\bSELECT\b[\s\S]*\bFROM\b", 4.0),
        (r"\bINSERT\s+INTO\b", 4.0),
        (r"\bCREATE\s+TABLE\b", 4.0),
    ),
    "sh": (
        (r"^#!", 3.0),
        (r"^\s*echo\s+", 2.0),
        (r"^\s*export\s+\w+=", 2.0),
    ),
}

#: Extensions the user may pin with ``--ext``.
EXTENSIONS = tuple(sorted(SIGNATURES)) + ("txt",)

#: Score below which the code is not recognisably any language.
MIN_LANGUAGE_SCORE = 3.0

_COMPILED = {
    ext: tuple((re.compile(pattern, re.MULTILINE), weight) for pattern, weight in rules)
    for ext, rules in SIGNATURES.items()
}


def pick_language(text: str) -> str:
    """Return the extension (no dot) that best fits ``text``, else ``txt``."""
    scores: dict[str, float] = {}
    for ext, rules in _COMPILED.items():
        score = 0.0
        for pattern, weight in rules:
            score += weight * min(len(pattern.findall(text)), 3)
        if score:
            scores[ext] = score
    if not scores:
        return "txt"
    best = max(scores.values())
    if best < MIN_LANGUAGE_SCORE:
        return "txt"
    winners = [ext for ext, score in scores.items() if score == best]
    return winners[0]


# -- file naming --------------------------------------------------------------

_NAME_PATTERNS: tuple[str, ...] = (
    r"\bclass\s+(\w+)",
    r"\binterface\s+(\w+)",
    r"^\s*class\s+(\w+)",
    r"^\s*(?:async\s+)?def\s+(\w+)\s*\(",
    r"\bfunction\s+(\w+)\s*\(",
    r"\b(?:public|private|protected)\s+(?:static\s+)?(?:final\s+)?[\w<>\[\]]+\s+(\w+)\s*\(",
    r"\bfn\s+(\w+)\s*\(",
    r"\bfunc\s+(\w+)\s*\(",
    r"^\s*[\w\*]+[\s\*]+(\w+)\s*\([^;]*$",
)


JAVA_LIKE = frozenset({"java", "cs"})


def name_hint(text: str, fallback: str = "code", *, lower: bool = True) -> str:
    """A short, safe file name taken from the first function or class defined.

    Java and C# class names keep their case (``Main.java``), because ``javac``
    and ``dotnet`` match the class name to the file name.
    """
    for pattern in _NAME_PATTERNS:
        match = re.search(pattern, text, re.MULTILINE)
        if match:
            name = re.sub(r"[^0-9A-Za-z_]+", "_", match.group(1)).strip("_")
            if lower:
                name = name.lower()
            name = name[:40]
            # ``__init__`` / ``_helper`` are not a useful file name; try the next
            # pattern so ``class Node:`` wins over its constructor.
            if name and not name.isdigit() and not name.startswith("_"):
                return name[:40]
    return fallback


def file_name(number: int, text: str, *, ext: str = "auto", numbered: bool = True) -> str:
    """``3`` + python text -> ``003_find_names.py``.

    ``numbered=False`` gives the plain name (``find_names.py``), which Java
    needs to compile a ``public class``.
    """
    chosen = ext if ext != "auto" else pick_language(text)
    hint = name_hint(text, lower=chosen not in JAVA_LIKE)
    return f"{number:03d}_{hint}.{chosen}" if numbered else f"{hint}.{chosen}"


def similarity(a: str, b: str) -> float:
    """0..1 similarity of two short texts, case and space insensitive."""
    left = " ".join(a.split()).lower()
    right = " ".join(b.split()).lower()
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


# -- junk lines ---------------------------------------------------------------

#: VS Code / browser chrome that shows up inside the captured rectangle.
_UI_WORDS = re.compile(
    r"^\s*(?:EXPLORER|EXTENSIONS?|OUTLINE|TIMELINE|SEARCH|PROBLEMS|DEBUG CONSOLE|"
    r"Extension:|Extensions|Bearded Theme|Theme:|Click and drag)\b"
)
_UI_BAR = re.compile(r"\|\s*[A-Za-z][\w']*(?:[ ,]+[A-Za-z][\w']*){2,}")
_BREADCRUMB = re.compile(r"\.(?:py|js|ts|tsx|jsx|java|c|cpp|h|go|rs|cs|rb|php|html|css)\b\S*-+\s*\S*[A-Z]")
_REPEAT_RUN = re.compile(r"([A-Za-z0-9])\1{2,}")
_LONG_WORD = re.compile(r"[A-Za-z]{18,}")
_LONE_LETTERS = re.compile(r"(?<!\S)[A-Za-z](?!\S)")
_DIGITS_ONLY = re.compile(r"\d{3,}")
_NOISE_ONLY = re.compile(r"[|~^`]{1,6}")
# A game box, a badge, a brand: a short run of capitals with no code punctuation.
_ALLCAPS = re.compile(r"^[A-Z0-9][A-Z0-9 '\-]{0,12}$")
# Popup and editor panel text: emoji picker, chat pane, sign-in button, banner.
_UI_POPUP = re.compile(
    r"\b(?:Emoji|Kaomoji|Open Chat|Build with Agent|Default Approvals|"
    r"Describe what to build|AI responses may be inaccurate|Sign In|"
    r"Go Live|Generate code|Start typing to dismiss)\b"
)
# A hover hint about a function: Python's ``print`` help, a signature bar.
_HOVER_HELP = re.compile(
    r"\b(?:Prints the values to a stream|string appended after the last value|"
    r"string inserted between values|file-like object|supports write|"
    r"default a newline|default a space|Read a string from standard input|"
    r"Valid bases|Return the integer)",
    re.IGNORECASE,
)
# A tab or title on its own: ``coffee.py``, ``dict.py`` - never a code line.
_FILE_TAB = re.compile(
    r"^[\w.\-]{1,40}\.(?:py|js|ts|tsx|jsx|java|c|cpp|h|go|rs|cs|rb|php|html|css)$"
)
_SINGLE_LETTER = re.compile(r"^[A-Za-z]$")
_PROSE_STOP = set("()[]{};=_<>.:#*\"'`/\\")


def is_junk_line(line: str) -> bool:
    """True when this line cannot be source code from a tutorial editor.

    Deliberately conservative: it only says yes for shapes that never occur in
    real code (a run of the same key, a long run of letters, a row of lone
    letters, a sentence with no operators, a UI banner).
    """
    text = line.strip()
    if not text:
        return False
    if _UI_WORDS.match(text) or _UI_BAR.search(text) or _BREADCRUMB.search(text):
        return True
    if _UI_POPUP.search(text) or _HOVER_HELP.search(text):
        return True
    if _FILE_TAB.match(text):
        return True
    if _NOISE_ONLY.fullmatch(text) or _DIGITS_ONLY.fullmatch(text):
        return True
    if _SINGLE_LETTER.fullmatch(text) or _ALLCAPS.fullmatch(text):
        return True
    if _REPEAT_RUN.search(text) or _LONG_WORD.search(text):
        return True
    if len(_LONE_LETTERS.findall(text)) >= 4:
        return True
    words = text.split()
    if (
        len(words) >= 5
        and not any(char in _PROSE_STOP for char in text)
        and not any(char.isdigit() for char in text)
    ):
        return True
    return False


def clean_text(text: str, *, max_blank_run: int = 1) -> str:
    """Blank junk lines, normalise indentation, trim the tail.

    Line count is preserved for junk lines (they become blank) so line ``37`` in
    the file is still line ``37`` of the editor.
    """
    out: list[str] = []
    blanks = 0
    for raw in text.splitlines():
        line = raw.replace("\t", "    ").rstrip()
        if is_junk_line(line):
            line = ""
        if not line.strip():
            blanks += 1
            if blanks > max_blank_run:
                continue
            out.append("")
            continue
        blanks = 0
        out.append(line)
    while out and not out[-1].strip():
        out.pop()
    if not out:
        return ""
    return "\n".join(out) + "\n"


def junk_count(text: str) -> int:
    return sum(1 for line in text.splitlines() if is_junk_line(line))


__all__ = [
    "EXTENSIONS",
    "clean_text",
    "file_name",
    "is_junk_line",
    "junk_count",
    "name_hint",
    "pick_language",
    "similarity",
]

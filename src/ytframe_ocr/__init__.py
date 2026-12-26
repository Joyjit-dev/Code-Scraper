"""ytframe-ocr: locally watch a coding tutorial or live stream, read what is on
screen with local OCR, and keep local files in sync with it.

Two modes: ``run_code`` writes one numbered source file per editor tab
(``001_name.py``, ``002_name.java``, ...) with the code from the screen, ``run``
appends only new on-screen text lines to a diff file.

The captured code is cleaned of window furniture and repaired: missing ``;``,
quotes, braces and indentation are put back by plain rules, not by a model.
"""

from .codecapture import CodeBundle, CodeDocument, CodeFileWriter, Part
from .codeclean import EXTENSIONS, clean_text, pick_language
from .codepipeline import CodeConfig, CodeSink, CodeStats, run_code
from .coderepair import RepairReport, repair_code
from .pipeline import PipelineConfig, RunStats, run
from .source import StreamSource, resolve_source
from .store import DiffTextStore, StoreConfig

__all__ = [
    "CodeBundle",
    "CodeConfig",
    "CodeDocument",
    "CodeFileWriter",
    "CodeSink",
    "CodeStats",
    "EXTENSIONS",
    "Part",
    "RepairReport",
    "PipelineConfig",
    "RunStats",
    "StreamSource",
    "resolve_source",
    "DiffTextStore",
    "StoreConfig",
    "clean_text",
    "pick_language",
    "repair_code",
    "run",
    "run_code",
]

__version__ = "0.5.0"

"""OCR backends (all local, no cloud calls)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..util import log
from .base import BaseOcr, OcrLine, OcrUnavailable

PREPROCESS_MODES = ("none", "contrast")


@dataclass
class PreprocessOptions:
    mode: str = "none"  # "contrast" = grayscale + autocontrast
    upscale: float = 1.0

    def __post_init__(self) -> None:
        if self.mode not in PREPROCESS_MODES:
            raise ValueError(f"preprocess mode must be one of {PREPROCESS_MODES}")

    def apply(self, image: np.ndarray) -> np.ndarray:
        if self.mode == "none" and self.upscale == 1.0:
            return image
        from PIL import Image, ImageOps

        img = Image.fromarray(image)
        if self.mode == "contrast":
            # cutoff=0 on purpose: with cutoff>0 a screen grab whose pixels are
            # almost all one background colour gets *inverted* by Pillow.
            img = ImageOps.autocontrast(ImageOps.grayscale(img), cutoff=0).convert("RGB")
        if self.upscale != 1.0:
            w, h = img.size
            img = img.resize(
                (max(1, int(w * self.upscale)), max(1, int(h * self.upscale))),
                Image.LANCZOS,
            )
        return np.asarray(img, dtype=np.uint8)


def _registry() -> dict:
    from .rapidocr_backend import RapidOcrEngine
    from .tesseract_backend import TesseractEngine

    return {"rapidocr": RapidOcrEngine, "tesseract": TesseractEngine}


AUTO_ORDER = ("rapidocr", "tesseract")


def create_engine(name: str = "auto", *, lang: str | None = None) -> BaseOcr:
    """Build an OCR engine. ``auto`` picks the first locally available backend."""
    available = _registry()
    if name != "auto":
        if name not in available:
            raise OcrUnavailable(
                f"unknown OCR engine {name!r}; choose from {', '.join(available)} or auto"
            )
        return available[name](lang=lang)

    problems: list[str] = []
    for candidate in AUTO_ORDER:
        try:
            engine = available[candidate](lang=lang)
        except OcrUnavailable as exc:
            problems.append(f"{candidate}: {exc}")
            continue
        log.debug("using OCR engine %s", engine.name)
        return engine
    raise OcrUnavailable(
        "no OCR engine is available. Install one of:\n"
        "  pip install rapidocr-onnxruntime   (recommended, no system deps)\n"
        "  pip install pytesseract  + install the tesseract binary\n"
        "Tried:\n  " + "\n  ".join(problems)
    )


__all__ = [
    "BaseOcr",
    "OcrLine",
    "OcrUnavailable",
    "PreprocessOptions",
    "create_engine",
]

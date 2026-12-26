"""Tesseract backend (optional; needs the tesseract binary on PATH)."""

from __future__ import annotations

import numpy as np

from .base import BaseOcr, OcrLine, OcrUnavailable


class TesseractEngine(BaseOcr):
    name = "tesseract"

    def __init__(self, lang: str | None = None):
        try:
            import pytesseract
        except ImportError as exc:
            raise OcrUnavailable("pytesseract is not installed (pip install pytesseract)") from exc
        self._tess = pytesseract
        self.lang = lang or "eng"
        try:
            pytesseract.get_tesseract_version()
        except Exception as exc:  # binary missing
            raise OcrUnavailable(
                f"the tesseract binary is not usable ({exc}). "
                "Install it: Windows winget install UB-Mannheim.TesseractOCR, "
                "macOS brew install tesseract, Debian/Ubuntu sudo apt install tesseract-ocr"
            ) from exc

    def read(self, image: np.ndarray) -> list[OcrLine]:
        from PIL import Image

        data = self._tess.image_to_data(
            Image.fromarray(image), lang=self.lang, output_type=self._tess.Output.DICT
        )
        n = len(data.get("text", []))
        rows: dict[tuple[int, int, int], list[int]] = {}
        for i in range(n):
            word = (data["text"][i] or "").strip()
            if not word:
                continue
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            rows.setdefault(key, []).append(i)

        lines: list[OcrLine] = []
        for indices in rows.values():
            words, scores = [], []
            x0 = y0 = float("inf")
            x1 = y1 = float("-inf")
            for i in indices:
                words.append(data["text"][i].strip())
                conf = data["conf"][i]
                scores.append(float(conf) / 100.0 if conf not in ("", "-1", None) else 0.0)
                left, top = data["left"][i], data["top"][i]
                width, height = data["width"][i], data["height"][i]
                x0, y0 = min(x0, left), min(y0, top)
                x1, y1 = max(x1, left + width), max(y1, top + height)
            text = " ".join(words)
            if not text:
                continue
            box = (float(x0), float(y0), float(x1), float(y1)) if x1 > x0 else None
            lines.append(OcrLine(text, sum(scores) / len(scores), box))
        return lines

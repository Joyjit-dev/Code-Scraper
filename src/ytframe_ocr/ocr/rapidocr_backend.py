"""RapidOCR backend: bundled ONNX models, CPU only, works fully offline."""

from __future__ import annotations

import numpy as np

from .base import BaseOcr, OcrLine, OcrUnavailable


def _box_from_points(points) -> tuple[float, float, float, float] | None:
    """Bounding box of a 4-point quadrilateral, or None if unparseable."""
    try:
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
    except (TypeError, IndexError, ValueError):
        return None
    if not xs or not ys:
        return None
    return min(xs), min(ys), max(xs), max(ys)


class RapidOcrEngine(BaseOcr):
    name = "rapidocr"

    def __init__(self, lang: str | None = None):
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:
            detail = str(exc)
            if "cv2" in detail or "libxcb" in detail or "libGL" in detail:
                raise OcrUnavailable(
                    "RapidOCR needs OpenCV, and this machine has no GUI libraries "
                    f"({detail}). On a headless server run: "
                    "pip uninstall -y opencv-python && pip install opencv-python-headless"
                ) from exc
            raise OcrUnavailable(
                "rapidocr-onnxruntime is not installed (pip install rapidocr-onnxruntime)"
            ) from exc
        # RapidOCR ships Chinese+English models; `lang` exists for API parity.
        self.lang = lang or "en"
        self._engine = RapidOCR()

    def read(self, image: np.ndarray) -> list[OcrLine]:
        bgr = np.ascontiguousarray(image[:, :, ::-1])
        return self._parse(self._engine(bgr))

    @staticmethod
    def _parse(output) -> list[OcrLine]:
        # rapidocr 1.x -> ([[box, text, score], ...], elapse)
        # rapidocr 2.x -> result object with .txts/.scores/.boxes
        result = output[0] if isinstance(output, tuple) else output
        if result is None:
            return []

        txts = getattr(result, "txts", None)
        if txts is not None:
            scores = getattr(result, "scores", None) or []
            boxes = getattr(result, "boxes", None)
            lines: list[OcrLine] = []
            for i, text in enumerate(txts):
                box = _box_from_points(boxes[i]) if boxes is not None and i < len(boxes) else None
                lines.append(
                    OcrLine(str(text), float(scores[i]) if i < len(scores) else 1.0, box)
                )
            return lines

        lines = []
        for item in result:
            try:
                points, text, score = item[0], item[1], float(item[2])
            except (TypeError, IndexError, ValueError):
                continue
            if isinstance(text, str):
                lines.append(OcrLine(text, score, _box_from_points(points)))
        return lines

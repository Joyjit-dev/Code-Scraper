"""Common interface for OCR engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in image pixels


class OcrUnavailable(RuntimeError):
    """The requested backend is not installed/usable on this machine."""


@dataclass
class OcrLine:
    text: str
    confidence: float = 1.0
    # Layout matters for code reconstruction; caption mode ignores it.
    box: Box | None = None

    @property
    def height(self) -> float:
        return (self.box[3] - self.box[1]) if self.box else 0.0

    @property
    def width(self) -> float:
        return (self.box[2] - self.box[0]) if self.box else 0.0

    @property
    def x_center(self) -> float:
        return ((self.box[0] + self.box[2]) / 2) if self.box else 0.0

    @property
    def y_center(self) -> float:
        return ((self.box[1] + self.box[3]) / 2) if self.box else 0.0


class BaseOcr(ABC):
    name = "base"

    def __init__(self, lang: str | None = None):
        self.lang = lang

    @abstractmethod
    def read(self, image: np.ndarray) -> list[OcrLine]:
        """Return recognised text lines for an RGB uint8 image."""

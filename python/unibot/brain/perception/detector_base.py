"""Detector backend interface for open-vocabulary/object detection."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass
class Detection:
    label: str
    score: float
    bbox: list[float]  # xyxy in pixels
    mask: Any = None
    attrs: dict[str, Any] = field(default_factory=dict)

    @property
    def uv(self) -> list[float]:
        x1, y1, x2, y2 = self.bbox
        return [float((x1 + x2) / 2), float((y1 + y2) / 2)]


class DetectorBackend:
    name: str = "base"

    def available(self) -> bool:
        return False

    def detect(self, rgb: np.ndarray, prompts: list[str] | None = None) -> list[Detection]:
        raise NotImplementedError

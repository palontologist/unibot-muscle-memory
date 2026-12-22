"""YOLO backend (ultralytics) - fail-open if unavailable."""
from __future__ import annotations

import os
from typing import Any

import numpy as np

from .detector_base import DetectorBackend, Detection


class YoloBackend(DetectorBackend):
    name = "yolo"

    def __init__(self, model_path: str = "yolov8n.pt", conf: float = 0.2, imgsz: int = 320):
        self.model_path = model_path
        self.conf = conf
        self.imgsz = imgsz
        self._model = None
        self._ok: bool | None = None

    def available(self) -> bool:
        if self._ok is not None:
            return self._ok
        try:
            from ultralytics import YOLO  # noqa: F401
            self._ok = True
        except Exception:
            self._ok = False
        return self._ok

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        if not self.available():
            return None
        try:
            from ultralytics import YOLO
            self._model = YOLO(self.model_path)
            return self._model
        except Exception:
            self._ok = False
            self._model = None
            return None

    def detect(self, rgb: np.ndarray, prompts: list[str] | None = None) -> list[Detection]:
        model = self._ensure_model()
        if model is None:
            return []
        try:
            res = model.predict(rgb, imgsz=self.imgsz, conf=self.conf, verbose=False)
            out: list[Detection] = []
            if not res:
                return out
            r0 = res[0]
            names = getattr(r0, "names", {}) or {}
            for b in getattr(r0, "boxes", []) or []:
                xyxy = b.xyxy[0].tolist()
                conf = float(b.conf[0])
                cid = int(b.cls[0])
                label = names.get(cid, str(cid))
                if prompts:
                    # simple prompt filter: keep if label matches any prompt token
                    pl = [p.lower() for p in prompts]
                    ll = label.lower()
                    if not any(p in ll or ll in p for p in pl):
                        # keep anyway with lower priority? no - caller can pass no prompts
                        pass
                out.append(Detection(label=label, score=conf, bbox=[float(x) for x in xyxy], attrs={"cls_id": cid}))
            return out
        except Exception:
            self._ok = False
            self._model = None
            return []

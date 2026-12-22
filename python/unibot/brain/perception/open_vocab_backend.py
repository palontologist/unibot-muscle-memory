"""Open-vocabulary detector backends.

Primary: YOLO-World (ultralytics) when installed.
Optional fallback: VLM-based object grounding via configured command/API, strictly
timeout-guarded and disabled by default. All paths fail-open.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from typing import Any

import numpy as np

from .detector_base import DetectorBackend, Detection


class YoloWorldBackend(DetectorBackend):
    name = "yolo_world"

    def __init__(self, model_path: str | None = None, conf: float = 0.2, imgsz: int = 320):
        self.model_path = model_path or os.environ.get("UNIBOT_YOLO_WORLD_MODEL", "yolov8s-worldv2.pt")
        self.conf = conf
        self.imgsz = imgsz
        self._model = None
        self._ok: bool | None = None
        self._last_prompts: tuple[str, ...] = ()

    def available(self) -> bool:
        if self._ok is not None:
            return self._ok
        try:
            from ultralytics import YOLOWorld  # noqa: F401
            self._ok = True
        except Exception:
            try:
                # some ultralytics versions expose YOLO with world models
                from ultralytics import YOLO  # noqa: F401
                self._ok = "world" in self.model_path.lower()
            except Exception:
                self._ok = False
        return self._ok

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        if not self.available():
            return None
        try:
            try:
                from ultralytics import YOLOWorld
                self._model = YOLOWorld(self.model_path)
            except Exception:
                from ultralytics import YOLO
                self._model = YOLO(self.model_path)
            return self._model
        except Exception:
            self._ok = False
            self._model = None
            return None

    def _set_prompts(self, model: Any, prompts: list[str]):
        if not prompts:
            return
        key = tuple(prompts)
        if key == self._last_prompts:
            return
        try:
            # ultralytics YOLO-World supports set_classes
            if hasattr(model, "set_classes"):
                model.set_classes(prompts)
                self._last_prompts = key
        except Exception:
            pass

    def detect(self, rgb: np.ndarray, prompts: list[str] | None = None) -> list[Detection]:
        model = self._ensure_model()
        if model is None:
            return []
        try:
            pr = [p.strip() for p in (prompts or []) if p and p.strip()]
            self._set_prompts(model, pr)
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
                out.append(Detection(label=str(label), score=conf, bbox=[float(x) for x in xyxy], attrs={"cls_id": cid, "backend": self.name}))
            return out
        except Exception:
            self._ok = False
            self._model = None
            return []


class VLMFallbackBackend(DetectorBackend):
    """Optional VLM fallback. Disabled by default.

    Enable with UNIBOT_VLM_FALLBACK=1 and set UNIBOT_VLM_DETECT_CMD to a command
    that reads JSON {"image_path":..., "prompts":[...]} from stdin and writes JSON
    [{"label":..., "score":..., "bbox":[x1,y1,x2,y2]}] to stdout. Strict timeout.
    """
    name = "vlm_fallback"

    def __init__(self, timeout_s: float = 4.0):
        self.timeout_s = float(os.environ.get("UNIBOT_VLM_TIMEOUT_S", str(timeout_s)))
        self.cmd = os.environ.get("UNIBOT_VLM_DETECT_CMD", "").strip()
        self.enabled = os.environ.get("UNIBOT_VLM_FALLBACK", "0") in ("1", "true", "True")

    def available(self) -> bool:
        return bool(self.enabled and self.cmd)

    def detect(self, rgb: np.ndarray, prompts: list[str] | None = None) -> list[Detection]:
        if not self.available():
            return []
        try:
            from PIL import Image
            with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as f:
                Image.fromarray(rgb.astype(np.uint8)).save(f.name)
                payload = json.dumps({"image_path": f.name, "prompts": list(prompts or [])})
                proc = subprocess.run(
                    self.cmd, shell=True, input=payload.encode("utf-8"), capture_output=True,
                    timeout=self.timeout_s, check=False,
                )
            if proc.returncode != 0:
                return []
            data = json.loads(proc.stdout.decode("utf-8") or "[]")
            out = []
            for d in data if isinstance(data, list) else []:
                bbox = d.get("bbox")
                if not (isinstance(bbox, list) and len(bbox) == 4):
                    continue
                out.append(Detection(
                    label=str(d.get("label", "object")),
                    score=float(d.get("score", 0.5)),
                    bbox=[float(x) for x in bbox],
                    attrs={"backend": self.name},
                ))
            return out
        except Exception:
            return []


# Backward-compatible name used by service.py
class OpenVocabBackend(YoloWorldBackend):
    name = "open_vocab"

    def __init__(self, model_path: str | None = None, conf: float = 0.2):
        super().__init__(model_path=model_path, conf=conf)
        self._vlm = VLMFallbackBackend()

    def available(self) -> bool:
        return super().available() or self._vlm.available()

    def detect(self, rgb: np.ndarray, prompts: list[str] | None = None) -> list[Detection]:
        dets = super().detect(rgb, prompts=prompts)
        if dets:
            return dets
        # VLM fallback only when explicitly enabled and YOLO-World didn't return results
        if self._vlm.available():
            return self._vlm.detect(rgb, prompts=prompts)
        return []

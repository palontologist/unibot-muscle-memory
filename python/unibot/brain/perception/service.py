"""Async-friendly (low-rate) perception service that produces scene graphs.

Fail-open: any error returns last good/empty scene graph. Designed to be called
from the control loop but only do work every `stride` steps.
"""
from __future__ import annotations

import os
import re
import time
from typing import Any

import numpy as np

from .detector_base import DetectorBackend, Detection
from .scene_graph import SceneGraph, SceneObject, SceneRelation
from .yolo_backend import YoloBackend
from .open_vocab_backend import OpenVocabBackend
from .tracker import SimpleTracker
from .attributes import extract_attrs
from .memory import SceneMemory


_STOP = {
    "the", "a", "an", "to", "into", "onto", "from", "with", "and", "then", "put", "place", "pick",
    "up", "down", "in", "on", "of", "for", "it", "its", "left", "right", "box", "task", "robot",
    "until", "make", "sure", "that", "is", "are", "be",
}


def _extract_prompts(instruction: str, extra: list[str] | None = None) -> list[str]:
    text = (instruction or "").lower()
    words = re.findall(r"[a-zA-Z][a-zA-Z_-]{2,}", text)
    prompts = []
    for w in words:
        if w in _STOP:
            continue
        if w not in prompts:
            prompts.append(w)
    for e in extra or []:
        e = e.strip().lower()
        if e and e not in prompts:
            prompts.append(e)
    return prompts[:12]


def _obs_rgb(obs: dict, cam_key: str) -> np.ndarray | None:
    arr = obs.get(cam_key)
    if arr is None:
        return None
    try:
        arr = np.asarray(arr)
        while arr.ndim > 3:
            arr = arr[-1]
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.shape[-1] != 3:
            return None
        return arr
    except Exception:
        return None


def _relation(a: SceneObject, b: SceneObject) -> str | None:
    ax, ay = a.uv
    bx, by = b.uv
    dx, dy = ax - bx, ay - by
    dist = (dx * dx + dy * dy) ** 0.5
    # cheap geometric relations in image space
    if dist < 0.12:
        return "near"
    # overlap-ish / inside proxy
    ax1, ay1, ax2, ay2 = a.bbox
    bx1, by1, bx2, by2 = b.bbox
    if ax1 >= bx1 and ay1 >= by1 and ax2 <= bx2 and ay2 <= by2:
        return "inside"
    if abs(ax - bx) < 0.1 and ay < by - 0.05:
        return "above"
    return None


class PerceptionService:
    def __init__(
        self,
        cameras: list[str] | None = None,
        stride: int | None = None,
        backend: str | None = None,
    ):
        self.cameras = cameras or ["observation.images.cam_left_high"]
        if stride is None:
            stride = int(os.environ.get("UNIBOT_PERCEPTION_STRIDE", "4"))
        self.stride = max(1, stride)
        backend = backend or os.environ.get("UNIBOT_PERCEPTION_BACKEND", "auto")
        self.backends: list[DetectorBackend] = []
        if backend in ("auto", "yolo"):
            self.backends.append(YoloBackend())
        if backend in ("auto", "open_vocab"):
            self.backends.append(OpenVocabBackend())
        self.tracker = SimpleTracker()
        self.memory = SceneMemory()
        self._last: SceneGraph = SceneGraph(source="init")
        self._last_step = -10**9
        self._prev_active: dict[str, dict] = {}

    def reset(self):
        self.tracker = SimpleTracker()
        self.memory = SceneMemory()
        self._last = SceneGraph(source="init")
        self._last_step = -10**9
        self._prev_active = {}

    def _detect_events(self, prev_active: dict[str, dict], objects: list[SceneObject]) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        cur_ids = {o.track_id for o in objects}
        for o in objects:
            prev = prev_active.get(o.track_id)
            if prev is None:
                events.append({"type": "appeared", "track_id": o.track_id, "label": o.label, "score": o.score})
                continue
            prev_color = prev.get("color_name")
            cur_color = (o.attrs or {}).get("color_name")
            if prev_color and cur_color and prev_color != cur_color:
                events.append({"type": "color_changed", "track_id": o.track_id, "label": o.label, "from": prev_color, "to": cur_color})
            prev_brown = float(prev.get("brown_score", 0.0) or 0.0)
            cur_brown = float((o.attrs or {}).get("brown_score", 0.0) or 0.0)
            if cur_brown - prev_brown >= 0.12:
                events.append({"type": "browning", "track_id": o.track_id, "label": o.label, "from": round(prev_brown, 3), "to": round(cur_brown, 3)})
        for tid, prev in prev_active.items():
            if tid not in cur_ids:
                events.append({"type": "disappeared", "track_id": tid, "label": prev.get("label", "")})
        return events[:24]

    def observe(self, obs: dict, instruction: str = "", step_count: int = 0, prompts: list[str] | None = None) -> SceneGraph:
        if (step_count - self._last_step) < self.stride and self._last.source != "init":
            return self._last
        try:
            cam = self.cameras[0]
            rgb = _obs_rgb(obs, cam)
            if rgb is None:
                return self._last
            pr = prompts or _extract_prompts(instruction)
            dets: list[Detection] = []
            source = "none"
            for b in self.backends:
                if not b.available() and b.name != "yolo":
                    continue
                try:
                    got = b.detect(rgb, prompts=pr)
                except Exception:
                    got = []
                if got:
                    dets = got
                    source = b.name
                    break
            if not dets and self._last.source != "init":
                self._last_step = step_count
                return self._last

            prev_active = dict(self._prev_active)
            tracks = self.tracker.update(dets[:20])
            H, W = rgb.shape[:2]
            objects: list[SceneObject] = []
            mem_records = []
            for t in tracks:
                prev = self.memory.get(t.track_id)
                prev_uv = (prev.last() or {}).get("uv") if prev else None
                attrs = extract_attrs(rgb, t.bbox, prev_uv=prev_uv)
                attrs.update({k: v for k, v in (t.attrs or {}).items() if k not in attrs})
                attrs["hits"] = t.hits
                attrs["age"] = t.age
                attrs["_active"] = True
                depth_m = None
                xyz = None
                try:
                    depth_arr = obs.get(cam.replace("images", "depth")) if isinstance(obs, dict) else None
                    if depth_arr is not None:
                        da = np.asarray(depth_arr)
                        while da.ndim > 2:
                            da = da[-1]
                        x1, y1, x2, y2 = [int(round(v)) for v in t.bbox]
                        x1 = max(0, min(da.shape[1]-1, x1)); x2 = max(x1+1, min(da.shape[1], x2))
                        y1 = max(0, min(da.shape[0]-1, y1)); y2 = max(y1+1, min(da.shape[0], y2))
                        patch = da[y1:y2, x1:x2].astype(np.float32)
                        if patch.size:
                            dval = float(np.nanmedian(patch))
                            if np.isfinite(dval) and dval > 0:
                                depth_m = dval
                                xyz = [float(attrs["uv"][0]), float(attrs["uv"][1]), depth_m]
                except Exception:
                    pass
                obj = SceneObject(
                    id=t.track_id,
                    track_id=t.track_id,
                    label=t.label,
                    score=float(t.score),
                    bbox=[float(x) for x in t.bbox],
                    uv=[float(attrs["uv"][0]), float(attrs["uv"][1])],
                    camera=cam,
                    attrs=attrs,
                    xyz=xyz,
                    depth_m=depth_m,
                    provenance={"source": source or "none", "frame_id": f"{cam}:t{step_count}", "ts_ms": time.time() * 1000},
                )
                objects.append(obj)
                rec = {
                    "id": t.track_id, "track_id": t.track_id, "label": t.label, "score": float(t.score),
                    "bbox": obj.bbox, "uv": obj.uv, "camera": cam,
                }
                rec.update(attrs)
                mem_records.append(rec)
            self.memory.update(mem_records, ts_ms=time.time() * 1000)
            events = self._detect_events(prev_active, objects)
            self._prev_active = {
                o.track_id: {
                    "label": o.label,
                    "color_name": (o.attrs or {}).get("color_name"),
                    "brown_score": float((o.attrs or {}).get("brown_score", 0.0) or 0.0),
                } for o in objects
            }

            relations: list[SceneRelation] = []
            for i, a in enumerate(objects):
                for b2 in objects[i + 1:]:
                    pred = _relation(a, b2)
                    if pred:
                        relations.append(SceneRelation(subj=a.id, pred=pred, obj=b2.id, score=0.6))
                    pred2 = _relation(b2, a)
                    if pred2 and pred2 != pred:
                        relations.append(SceneRelation(subj=b2.id, pred=pred2, obj=a.id, score=0.6))

            targets = {"prompts": pr}
            if pr:
                for p in pr:
                    best = None
                    for o in objects:
                        if p in o.label.lower() or o.label.lower() in p:
                            best = o if best is None or o.score > best.score else best
                    if best is not None:
                        targets["current"] = best.label
                        targets["current_id"] = best.id
                        targets["current_track_id"] = best.track_id
                        break

            temporal = {
                "tracked_objects": self.memory.summary(n=12),
                "n_tracks": len(self.memory.objects),
                "recent_events": events[-8:],
            }
            sg = SceneGraph(
                ts_ms=time.time() * 1000,
                frame_id=f"{cam}:t{step_count}",
                instruction=instruction,
                objects=objects,
                relations=relations,
                targets=targets,
                events=events,
                temporal=temporal,
                confidence=float(max([o.score for o in objects], default=0.0)),
                source=source or "none",
            )
            self._last = sg
            self._last_step = step_count
            return sg
        except Exception:
            self._last_step = step_count
            return self._last

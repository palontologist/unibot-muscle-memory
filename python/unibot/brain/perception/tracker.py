"""Simple IoU/centroid tracker for stable object IDs across frames."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .detector_base import Detection


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ba = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    den = aa + ba - inter
    return float(inter / den) if den > 0 else 0.0


@dataclass
class Track:
    track_id: str
    label: str
    bbox: list[float]
    score: float
    age: int = 0
    hits: int = 1
    misses: int = 0
    attrs: dict = field(default_factory=dict)


class SimpleTracker:
    def __init__(self, iou_thresh: float = 0.3, max_misses: int = 8):
        self.iou_thresh = iou_thresh
        self.max_misses = max_misses
        self._tracks: list[Track] = []
        self._next = 1

    def update(self, detections: list[Detection]) -> list[Track]:
        # greedy matching by IoU, same-label preferred
        used = set()
        for t in self._tracks:
            t.age += 1
            t.misses += 1
        for di, d in enumerate(detections):
            best_i, best_score = -1, 0.0
            for ti, t in enumerate(self._tracks):
                if ti in used:
                    continue
                iou = _iou(d.bbox, t.bbox)
                label_bonus = 0.15 if d.label.lower() == t.label.lower() else 0.0
                s = iou + label_bonus
                if s > best_score:
                    best_score, best_i = s, ti
            if best_i >= 0 and best_score >= self.iou_thresh:
                t = self._tracks[best_i]
                t.bbox = [float(x) for x in d.bbox]
                t.score = float(d.score)
                t.label = d.label or t.label
                t.hits += 1
                t.misses = 0
                t.attrs.update(d.attrs or {})
                used.add(best_i)
            else:
                tid = f"trk{self._next}:{d.label}"
                self._next += 1
                self._tracks.append(Track(tid, d.label, [float(x) for x in d.bbox], float(d.score), age=0, hits=1, misses=0, attrs=dict(d.attrs or {})))
        self._tracks = [t for t in self._tracks if t.misses <= self.max_misses]
        # return active tracks (recently seen)
        return [t for t in self._tracks if t.misses == 0]

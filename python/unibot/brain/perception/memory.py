"""Temporal working memory for tracked scene objects."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any
import time


@dataclass
class ObjectMemory:
    track_id: str
    label: str
    history: deque = field(default_factory=lambda: deque(maxlen=120))  # ~last 120 observations

    def add(self, obs: dict[str, Any]):
        self.history.append(obs)

    def last(self) -> dict[str, Any] | None:
        return self.history[-1] if self.history else None

    def values(self, key: str, n: int = 30) -> list[float]:
        out = []
        for h in list(self.history)[-n:]:
            v = h.get(key)
            if isinstance(v, (int, float)):
                out.append(float(v))
        return out

    def trend(self, key: str, n: int = 20) -> float:
        vals = self.values(key, n=n)
        if len(vals) < 2:
            return 0.0
        # simple slope (last - first) normalized
        return float(vals[-1] - vals[0])

    def stable(self, key: str, n: int = 10, tol: float = 0.05) -> bool:
        vals = self.values(key, n=n)
        if len(vals) < max(3, n // 2):
            return False
        return float(max(vals) - min(vals)) <= tol

    def above_for(self, key: str, threshold: float, n: int = 5) -> bool:
        vals = self.values(key, n=n)
        return len(vals) >= n and all(v >= threshold for v in vals)


class SceneMemory:
    def __init__(self):
        self.objects: dict[str, ObjectMemory] = {}

    def update(self, tracks: list[dict[str, Any]], ts_ms: float | None = None):
        ts = ts_ms if ts_ms is not None else time.time() * 1000
        seen = set()
        for t in tracks:
            tid = str(t.get("track_id") or t.get("id") or "")
            if not tid:
                continue
            seen.add(tid)
            mem = self.objects.get(tid)
            if mem is None:
                mem = ObjectMemory(track_id=tid, label=str(t.get("label", "")))
                self.objects[tid] = mem
            mem.label = str(t.get("label", mem.label))
            rec = {"ts_ms": ts, **t}
            mem.add(rec)
        # keep unseen objects for a while? we can prune later by age externally
        return self

    def get(self, track_id: str) -> ObjectMemory | None:
        return self.objects.get(track_id)

    def find_by_label(self, label: str) -> ObjectMemory | None:
        l = label.lower()
        best = None
        for m in self.objects.values():
            if l in m.label.lower() or m.label.lower() in l:
                last = m.last() or {}
                score = float(last.get("score", 0.0))
                if best is None or score > float((best.last() or {}).get("score", 0.0)):
                    best = m
        return best

    def summary(self, n: int = 8) -> list[dict[str, Any]]:
        out = []
        for m in self.objects.values():
            last = m.last()
            if not last:
                continue
            out.append({
                "track_id": m.track_id,
                "label": m.label,
                "uv": last.get("uv"),
                "color_name": last.get("color_name"),
                "brown_score": last.get("brown_score"),
                "motion": last.get("motion"),
                "trend_brown": round(m.trend("brown_score", n=20), 4),
            })
        out.sort(key=lambda x: (x.get("brown_score") or 0.0), reverse=True)
        return out[:n]

"""Simple condition monitors for brain-first goal verification.

These operate on structured scene memory/attributes, not raw VLM reasoning.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

from .perception.memory import SceneMemory


@dataclass
class ConditionStatus:
    ok: bool
    done: bool
    progress: float
    confidence: float
    evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ConditionMonitor:
    def evaluate(self, condition: dict[str, Any], memory: SceneMemory) -> ConditionStatus:
        ctype = (condition.get("type") or "unknown").lower()
        if ctype == "until_color":
            return self._until_color(condition, memory)
        if ctype == "until_near":
            return self._until_near(condition, memory)
        if ctype in ("until_visible", "find"):
            return self._until_visible(condition, memory)
        if ctype == "until_timeout":
            return ConditionStatus(True, False, 0.0, 0.0, {"reason": "timeout_handled_by_runtime"})
        return ConditionStatus(False, False, 0.0, 0.0, {"reason": f"unknown_condition:{ctype}"})

    def _obj(self, memory: SceneMemory, target: str):
        if not target:
            return None
        # allow track_id or label
        m = memory.get(target)
        if m is not None:
            return m
        return memory.find_by_label(target)

    def _until_color(self, cond: dict[str, Any], memory: SceneMemory) -> ConditionStatus:
        target = str(cond.get("target") or cond.get("object") or "")
        key = str(cond.get("key") or "brown_score")
        threshold = float(cond.get("threshold", 0.6))
        stable_n = int(cond.get("stable_for", 5))
        m = self._obj(memory, target)
        if m is None:
            return ConditionStatus(False, False, 0.0, 0.1, {"reason": "target_not_seen", "target": target})
        vals = m.values(key, n=max(stable_n, 10))
        last = vals[-1] if vals else 0.0
        prog = max(0.0, min(1.0, last / threshold if threshold > 0 else 1.0))
        done = m.above_for(key, threshold, n=stable_n)
        trend = m.trend(key, n=20)
        return ConditionStatus(True, done, prog, 0.7 if done else 0.4, {
            "target": target, "key": key, "last": round(last, 4), "threshold": threshold,
            "trend": round(trend, 4), "stable_for": stable_n, "color_name": (m.last() or {}).get("color_name"),
        })

    def _until_visible(self, cond: dict[str, Any], memory: SceneMemory) -> ConditionStatus:
        target = str(cond.get("target") or "")
        m = self._obj(memory, target)
        if m is None:
            return ConditionStatus(False, False, 0.0, 0.1, {"reason": "target_not_seen", "target": target})
        last = m.last() or {}
        conf = float(last.get("score", 0.5))
        return ConditionStatus(True, True, 1.0, conf, {"target": target, "uv": last.get("uv")})

    def _until_near(self, cond: dict[str, Any], memory: SceneMemory) -> ConditionStatus:
        a = self._obj(memory, str(cond.get("a") or cond.get("target") or ""))
        b = self._obj(memory, str(cond.get("b") or cond.get("dest") or ""))
        dist_thresh = float(cond.get("dist", 0.12))
        if a is None or b is None:
            return ConditionStatus(False, False, 0.0, 0.1, {"reason": "missing_object"})
        ua, ub = (a.last() or {}).get("uv"), (b.last() or {}).get("uv")
        if not ua or not ub:
            return ConditionStatus(False, False, 0.0, 0.1, {"reason": "missing_uv"})
        dx, dy = float(ua[0]) - float(ub[0]), float(ua[1]) - float(ub[1])
        dist = (dx * dx + dy * dy) ** 0.5
        done = dist <= dist_thresh
        prog = max(0.0, min(1.0, 1.0 - dist / max(dist_thresh * 4, 1e-6)))
        return ConditionStatus(True, done, prog, 0.6, {"dist": round(dist, 4), "threshold": dist_thresh})

"""Visual/subgoal verifier: checks goal completion from scene + temporal memory."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

from .perception.scene_graph import SceneGraph


@dataclass
class VerificationResult:
    status: str  # success|in_progress|failed|unknown
    confidence: float
    evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GoalVerifier:
    def __init__(self):
        try:
            from .conditions import ConditionMonitor
            self.conditions = ConditionMonitor()
        except Exception:
            self.conditions = None

    def verify(self, goal: dict[str, Any], scene: SceneGraph, obs: dict | None = None, history: list[dict] | None = None, memory: Any = None) -> VerificationResult:
        """Heuristic/temporal verifier. Fail-open when uncertain."""
        try:
            gtype = (goal.get("type") or "unknown").lower()
            target = (goal.get("target") or "").lower()
            cond = goal.get("condition")

            # Condition-first verification (brain articulation over time).
            if cond and isinstance(cond, dict) and self.conditions is not None and memory is not None:
                cs = self.conditions.evaluate(cond, memory)
                if cs.done:
                    return VerificationResult("success", float(cs.confidence), {"condition": cond, "condition_status": cs.to_dict()})
                if cs.ok:
                    return VerificationResult("in_progress", float(cs.confidence), {"condition": cond, "condition_status": cs.to_dict()})
                # If condition not evaluable, fall through to heuristic checks.

            # "stir/mix until brown" style: infer condition from text when absent.
            text = (goal.get("text") or "").lower()
            if memory is not None and self.conditions is not None and ("until" in text):
                if "brown" in text or "golden" in text or "dark" in text:
                    inferred = {"type": "until_color", "target": target, "key": "brown_score", "threshold": 0.55 if "brown" in text else 0.45, "stable_for": 5}
                    cs = self.conditions.evaluate(inferred, memory)
                    if cs.done:
                        return VerificationResult("success", float(cs.confidence), {"condition": inferred, "condition_status": cs.to_dict()})
                    return VerificationResult("in_progress", max(0.2, float(cs.confidence)), {"condition": inferred, "condition_status": cs.to_dict()})

            if not target:
                return VerificationResult("unknown", 0.0, {"reason": "no_target"})
            obj = scene.best(target)
            if obj is None:
                return VerificationResult("unknown", 0.2, {"reason": "target_not_seen", "target": target})
            if gtype in ("find", "locate", "detect"):
                return VerificationResult("success", float(obj.score), {"target": target, "object_id": obj.id, "uv": obj.uv})
            if gtype in ("place", "put", "inside", "on"):
                dest = (goal.get("dest") or goal.get("destination") or "").lower()
                for r in scene.relations:
                    if r.pred in ("on", "inside", "in", "near") and (target in r.subj.lower() or target == r.subj.lower()):
                        if not dest or dest in r.obj.lower():
                            return VerificationResult("success", float(r.score), {"relation": r.to_dict()})
                return VerificationResult("in_progress", 0.4 * float(obj.score), {"target": target, "visible": True})
            if gtype in ("close", "open"):
                try:
                    from .vlm_fallback import maybe_vlm_verify
                    v = maybe_vlm_verify(goal, scene=scene.to_dict() if hasattr(scene, "to_dict") else None)
                    if v and v.get("status") in {"success", "in_progress", "failed", "unknown"}:
                        return VerificationResult(str(v["status"]), float(v.get("confidence", 0.2)), {"reason": "vlm_fallback", **(v.get("evidence") or {})})
                except Exception:
                    pass
                return VerificationResult("unknown", 0.2, {"reason": "needs_state_or_vlm", "target": target})
            if gtype in ("stir", "mix", "pour", "wait"):
                # Temporal/condition actions: without explicit condition, report in-progress while target visible.
                return VerificationResult("in_progress", 0.35 * float(obj.score), {"target": target, "action": gtype, "visible": True})
            # Optional VLM fallback for unsupported/ambiguous goals.
            try:
                from .vlm_fallback import maybe_vlm_verify
                v = maybe_vlm_verify(goal, scene=scene.to_dict() if hasattr(scene, "to_dict") else None)
                if v and v.get("status") in {"success", "in_progress", "failed", "unknown"}:
                    return VerificationResult(str(v["status"]), float(v.get("confidence", 0.3)), {"reason": "vlm_fallback", **(v.get("evidence") or {})})
            except Exception:
                pass
            return VerificationResult("in_progress", 0.3, {"reason": "unsupported_goal_type", "goal_type": gtype})
        except Exception as e:
            return VerificationResult("unknown", 0.0, {"error": str(e)})

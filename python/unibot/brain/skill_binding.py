"""Bind subgoals/conditions to concrete skills with scene object parameters.

This is the brain articulation layer: it maps "stir until brown" + scene memory
to an executable intent like stir(tool=spatula_track, target=meat_track, until=...).
It does not replace low-level engrams; it provides structured intent/params.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

from .capabilities import CapabilityRegistry
from .perception.scene_graph import SceneGraph
from .perception.memory import SceneMemory


_TOOL_LABELS = {
    "spatula", "spoon", "ladle", "whisk", "tongs", "knife", "fork", "scoop",
    "brush", "pen", "pencil", "screwdriver", "hammer", "tool",
}
_FOOD_LABELS = {
    "meat", "steak", "chicken", "patty", "food", "vegetable", "onion", "egg",
    "pancake", "bread", "sauce", "soup", "water", "liquid",
}


@dataclass
class BoundSkill:
    skill: str
    params: dict[str, Any]
    condition: dict[str, Any] | None
    condition_status: dict[str, Any] | None
    confidence: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _find_object(scene: SceneGraph, memory: SceneMemory | None, *labels: str) -> dict[str, Any] | None:
    labels_l = [l.lower() for l in labels if l]
    # prefer current scene objects
    best = None
    for o in scene.objects:
        ol = o.label.lower()
        if any(l in ol or ol in l for l in labels_l):
            cand = {"id": o.id, "track_id": getattr(o, "track_id", o.id), "label": o.label, "score": o.score, "uv": o.uv, "attrs": o.attrs}
            if best is None or cand["score"] > best["score"]:
                best = cand
    if best:
        return best
    if memory is not None:
        for l in labels_l:
            m = memory.find_by_label(l)
            if m and m.last():
                last = m.last()
                return {"id": m.track_id, "track_id": m.track_id, "label": m.label, "score": float(last.get("score", 0.0)), "uv": last.get("uv"), "attrs": last}
    return None


def _labels_for_role(role: str, target: str) -> list[str]:
    t = (target or "").lower().strip()
    if role == "tool":
        out = [t] if t else []
        out += [x for x in _TOOL_LABELS if x not in out]
        return out
    if role == "food":
        out = [t] if t else []
        out += [x for x in _FOOD_LABELS if x not in out]
        return out
    return [t] if t else []


class SkillBinder:
    def __init__(self, capabilities: CapabilityRegistry | None = None):
        self.cap = capabilities or CapabilityRegistry.default()

    def bind(self, subgoal: dict[str, Any], scene: SceneGraph, memory: SceneMemory | None = None, verify: dict[str, Any] | None = None) -> BoundSkill | None:
        if not subgoal:
            return None
        gtype = (subgoal.get("type") or "do").lower()
        target = str(subgoal.get("target") or "")
        text = (subgoal.get("text") or "").lower()
        cond = subgoal.get("condition")
        cond_status = (verify or {}).get("condition_status") if isinstance(verify, dict) else None

        # map to capability primitive when possible
        skill = gtype
        if gtype in ("pick", "grab"):
            skill = "grasp"
        if gtype not in self.cap.primitives and gtype in ("stir", "mix", "pour", "wait"):
            # allow as high-level intent even if not a low-level primitive
            pass
        elif gtype not in self.cap.primitives and skill not in self.cap.primitives:
            skill = "scan" if target else "scan"

        params: dict[str, Any] = {"instruction": subgoal.get("text", "")}
        if target:
            obj = _find_object(scene, memory, target)
            if obj:
                params["target"] = obj["label"]
                params["target_track_id"] = obj["track_id"]
                params["target_uv"] = obj.get("uv")

        # tool binding for manipulation/cooking-like actions
        if gtype in ("stir", "mix", "pour", "push", "press"):
            tool = _find_object(scene, memory, "spatula", "spoon", "ladle", "whisk", "tongs", "tool")
            if tool:
                params["tool"] = tool["label"]
                params["tool_track_id"] = tool["track_id"]
                params["tool_uv"] = tool.get("uv")
            # if target is tool-like in text, try to swap
            if "spatula" in text and "tool" not in params:
                sp = _find_object(scene, memory, "spatula")
                if sp:
                    params["tool"] = sp["label"]
                    params["tool_track_id"] = sp["track_id"]

        # destination binding
        dest = subgoal.get("dest")
        if dest:
            dobj = _find_object(scene, memory, str(dest))
            if dobj:
                params["dest"] = dobj["label"]
                params["dest_track_id"] = dobj["track_id"]
                params["dest_uv"] = dobj.get("uv")
            else:
                params["dest"] = dest

        # hand/tool capability binding
        dom = "right"
        tool_name = self.cap.tool_for_hand(dom) or self.cap.tool_for_hand("left")
        if tool_name:
            params["gripper"] = tool_name

        if cond_status:
            params["condition_progress"] = cond_status.get("progress")
            params["condition_done"] = cond_status.get("done")
        elif isinstance(verify, dict):
            params["condition_progress"] = verify.get("evidence", {}).get("condition_status", {}).get("progress")

        conf = 0.5
        if params.get("target_track_id"):
            conf += 0.2
        if params.get("tool_track_id") or gtype not in ("stir", "mix", "pour"):
            conf += 0.1
        if isinstance(verify, dict):
            conf = max(conf, float(verify.get("confidence", 0.0)) * 0.8)
        conf = min(1.0, conf)

        reason = "bound_from_scene_memory"
        if not params.get("target_track_id") and target:
            reason = "target_not_bound"
        return BoundSkill(skill=skill, params=params, condition=cond if isinstance(cond, dict) else None, condition_status=cond_status, confidence=conf, reason=reason)

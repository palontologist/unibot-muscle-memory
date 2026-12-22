"""Affordance reasoning: map scene objects to feasible/safe actions."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

from .capabilities import CapabilityRegistry
from .perception.scene_graph import SceneGraph, SceneObject


@dataclass
class Affordance:
    object_id: str
    label: str
    action: str
    tool: str | None
    score: float
    risk: str = "medium"
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _object_class(label: str) -> str:
    l = label.lower()
    if any(k in l for k in ["box", "case", "bag", "drawer", "container", "bin", "cupboard"]):
        return "container"
    if any(k in l for k in ["table", "shelf", "desk", "surface", "floor"]):
        return "surface"
    if any(k in l for k in ["cloth", "towel", "cable", "bag", "soft"]):
        return "deformable"
    if any(k in l for k in ["phone", "cup", "bottle", "book", "pen", "pencil", "tool", "tray", "block", "object"]):
        return "graspable"
    return "unknown"


class AffordanceEngine:
    def __init__(self, capabilities: CapabilityRegistry | None = None):
        self.cap = capabilities or CapabilityRegistry.default()

    def infer(self, scene: SceneGraph, instruction: str = "", dominant_hand: str = "right") -> list[Affordance]:
        out: list[Affordance] = []
        tool = self.cap.tool_for_hand(dominant_hand) or self.cap.tool_for_hand("right") or self.cap.tool_for_hand("left")
        for obj in scene.objects:
            cls = _object_class(obj.label)
            actions = self.cap.affordance_defaults.get(cls, self.cap.affordance_defaults.get("unknown", ["scan"]))
            for a in actions:
                if not self.cap.can_do(a):
                    continue
                ok, reason = self.cap.validate_action({"primitive": a, "allow_restricted": False})
                risk = "low" if cls in ("graspable", "surface") else "medium"
                if cls == "unknown":
                    risk = "high"
                score = float(obj.score) * (0.9 if ok else 0.2)
                if a in ("grasp", "reach", "lift", "place"):
                    score *= 1.0 if tool else 0.5
                out.append(Affordance(obj.id, obj.label, a, tool, min(1.0, score), risk, reason if not ok else cls))
        out.sort(key=lambda x: x.score, reverse=True)
        return out

    def best_for_target(self, scene: SceneGraph, target_label: str, dominant_hand: str = "right") -> Affordance | None:
        affs = self.infer(scene, dominant_hand=dominant_hand)
        tl = target_label.lower()
        cands = [a for a in affs if tl in a.label.lower() or a.label.lower() in tl]
        return cands[0] if cands else (affs[0] if affs else None)

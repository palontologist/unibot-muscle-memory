"""Robot capability/body schema: tools, limits, movement primitives/emotes.

This is the generalized "body knowledge" the brain uses to plan and to keep
actions safe. It is config-driven and fail-open (missing config => conservative
defaults). Perception/planner may propose actions, but execution must pass
capability + safety validation (ModelOutput != Command).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CAPABILITIES = REPO_ROOT / "artifacts" / "unibot" / "brain" / "capabilities.json"


@dataclass
class JointLimit:
    name: str
    min: float = -3.14
    max: float = 3.14
    max_vel: float = 2.0
    max_effort: float = 50.0


@dataclass
class ToolCapability:
    name: str
    type: str = "gripper"
    joints: list[str] = field(default_factory=list)
    min_width: float = 0.0
    max_width: float = 1.0
    max_force: float = 20.0
    actions: list[str] = field(default_factory=lambda: ["open", "close", "grasp", "release"])


@dataclass
class MovementPrimitive:
    name: str
    description: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    preconditions: list[str] = field(default_factory=list)
    postconditions: list[str] = field(default_factory=list)
    safety_class: str = "normal"  # normal|cautious|restricted
    max_duration_s: float = 10.0


@dataclass
class CapabilityRegistry:
    robot: str = "unknown"
    cameras: list[str] = field(default_factory=lambda: ["observation.images.cam_left_high"])
    joints: dict[str, JointLimit] = field(default_factory=dict)
    tools: dict[str, ToolCapability] = field(default_factory=dict)
    primitives: dict[str, MovementPrimitive] = field(default_factory=dict)
    affordance_defaults: dict[str, list[str]] = field(default_factory=dict)
    workspace: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "CapabilityRegistry":
        p = Path(path) if path else DEFAULT_CAPABILITIES
        if not p.exists():
            return cls.default()
        try:
            data = json.loads(p.read_text())
        except Exception:
            return cls.default()
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CapabilityRegistry":
        reg = cls(robot=data.get("robot", "unknown"), raw=data)
        reg.cameras = list(data.get("cameras") or reg.cameras)
        reg.workspace = dict(data.get("workspace") or {})
        for k, v in (data.get("joints") or {}).items():
            if isinstance(v, dict):
                reg.joints[k] = JointLimit(name=k, **{kk: vv for kk, vv in v.items() if kk in {"min","max","max_vel","max_effort"}})
        for k, v in (data.get("tools") or {}).items():
            if isinstance(v, dict):
                reg.tools[k] = ToolCapability(name=k, **{kk: vv for kk, vv in v.items() if kk in {"type","joints","min_width","max_width","max_force","actions"}})
        for k, v in (data.get("primitives") or {}).items():
            if isinstance(v, dict):
                reg.primitives[k] = MovementPrimitive(name=k, **{kk: vv for kk, vv in v.items() if kk in {"description","params","preconditions","postconditions","safety_class","max_duration_s"}})
        reg.affordance_defaults = dict(data.get("affordance_defaults") or cls.default().affordance_defaults)
        if not reg.tools:
            reg.tools = cls.default().tools
        if not reg.primitives:
            reg.primitives = cls.default().primitives
        return reg

    @classmethod
    def default(cls) -> "CapabilityRegistry":
        reg = cls(robot="g1_dex1")
        reg.tools = {
            "left_gripper": ToolCapability("left_gripper", joints=["observation.state.left_gripper"], max_width=1.0),
            "right_gripper": ToolCapability("right_gripper", joints=["observation.state.right_gripper"], max_width=1.0),
        }
        reg.primitives = {
            "scan": MovementPrimitive("scan", "Observe scene/camera sweep without contact", safety_class="normal"),
            "look_at": MovementPrimitive("look_at", "Orient view toward target", params={"target": "object_id"}),
            "home": MovementPrimitive("home", "Return to safe home pose", safety_class="normal"),
            "reach": MovementPrimitive("reach", "Move end-effector toward target", params={"target": "object_id"}, safety_class="cautious"),
            "grasp": MovementPrimitive("grasp", "Close gripper on target", params={"tool": "left_gripper"}, preconditions=["target_visible"], safety_class="cautious"),
            "lift": MovementPrimitive("lift", "Lift held object", preconditions=["held"], safety_class="cautious"),
            "place": MovementPrimitive("place", "Place held object at target", preconditions=["held"], safety_class="cautious"),
            "release": MovementPrimitive("release", "Open gripper/release object", safety_class="normal"),
            "retract": MovementPrimitive("retract", "Retract arm to safe pose", safety_class="normal"),
            "stir": MovementPrimitive("stir", "Stir contents with a held tool until condition met", params={"tool": "object_id", "target": "object_id"}, preconditions=["tool_held", "target_visible"], safety_class="cautious", max_duration_s=120.0),
            "mix": MovementPrimitive("mix", "Mix contents with a held tool", params={"tool": "object_id", "target": "object_id"}, preconditions=["tool_held", "target_visible"], safety_class="cautious", max_duration_s=120.0),
            "pour": MovementPrimitive("pour", "Pour from held container into target", params={"target": "object_id", "dest": "object_id"}, preconditions=["held"], safety_class="cautious", max_duration_s=30.0),
            "wait": MovementPrimitive("wait", "Wait/monitor until condition met", params={"condition": "dict"}, safety_class="normal", max_duration_s=300.0),
            "wave": MovementPrimitive("wave", "Expressive/emote gesture", safety_class="restricted", max_duration_s=3.0),
            "nod": MovementPrimitive("nod", "Expressive/emote gesture", safety_class="restricted", max_duration_s=2.0),
        }
        reg.affordance_defaults = {
            "graspable": ["grasp", "lift", "place", "release"],
            "container": ["place", "open", "close", "inspect"],
            "surface": ["place", "push"],
            "deformable": ["grasp", "lift", "place"],
            "unknown": ["scan", "look_at", "reach"],
        }
        return reg

    def can_do(self, primitive: str) -> bool:
        return primitive in self.primitives

    def tool_for_hand(self, hand: str) -> str | None:
        k = f"{hand}_gripper"
        return k if k in self.tools else None

    def validate_action(self, action: dict[str, Any]) -> tuple[bool, str]:
        prim = action.get("primitive") or action.get("action")
        if prim and prim not in self.primitives:
            return False, f"unknown primitive: {prim}"
        p = self.primitives.get(prim)
        if p and p.safety_class == "restricted" and not action.get("allow_restricted", False):
            return False, f"restricted primitive requires explicit allow: {prim}"
        return True, "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "robot": self.robot,
            "cameras": list(self.cameras),
            "workspace": self.workspace,
            "joints": {k: vars(v) for k, v in self.joints.items()},
            "tools": {k: vars(v) for k, v in self.tools.items()},
            "primitives": {k: vars(v) for k, v in self.primitives.items()},
            "affordance_defaults": self.affordance_defaults,
        }

"""Explicit skill library/tool contracts.

Contracts make learned movements/emotes callable and safe: params, preconditions,
success predicates, safety bounds, and implementation binding.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SKILLS_DIR = REPO_ROOT / "artifacts" / "unibot" / "brain" / "skill_contracts"


@dataclass
class SkillContract:
    name: str
    description: str = ""
    kind: str = "learned"  # learned|procedural|emote|composite
    inputs: dict[str, Any] = field(default_factory=dict)
    preconditions: list[dict[str, Any]] = field(default_factory=list)
    success: list[dict[str, Any]] = field(default_factory=list)
    safety: dict[str, Any] = field(default_factory=dict)
    implementation: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SkillLibrary:
    def __init__(self, skills_dir: str | Path | None = None):
        self.skills_dir = Path(skills_dir) if skills_dir else DEFAULT_SKILLS_DIR
        self.contracts: dict[str, SkillContract] = {}
        self.load()

    def load(self):
        self.contracts = self._builtin()
        if self.skills_dir.exists():
            for p in sorted(self.skills_dir.glob("*.json")):
                try:
                    data = json.loads(p.read_text())
                    if isinstance(data, dict) and data.get("name"):
                        c = SkillContract(**{k: v for k, v in data.items() if k in SkillContract.__dataclass_fields__})
                        self.contracts[c.name] = c
                except Exception:
                    continue

    def get(self, name: str) -> SkillContract | None:
        return self.contracts.get(name)

    def as_prompt_summary(self, limit: int = 12) -> list[dict[str, Any]]:
        out = []
        for c in list(self.contracts.values())[:limit]:
            out.append({"name": c.name, "kind": c.kind, "inputs": list(c.inputs.keys()), "preconditions": c.preconditions, "success": c.success})
        return out

    @staticmethod
    def _builtin() -> dict[str, SkillContract]:
        defs = [
            SkillContract("scan", "Observe scene and update object memory", "procedural", inputs={"camera": "str"}, success=[{"type": "scene_updated"}]),
            SkillContract("reach", "Move end-effector toward target", "learned", inputs={"target_track_id": "str", "hand": "str"}, preconditions=[{"type": "target_visible"}], success=[{"type": "near_target"}], safety={"max_duration_s": 15}),
            SkillContract("grasp", "Close gripper on target", "learned", inputs={"target_track_id": "str", "hand": "str"}, preconditions=[{"type": "near_target"}], success=[{"type": "held"}], safety={"max_force": 20}),
            SkillContract("pick_place", "Pick and place target", "composite", inputs={"target_track_id": "str", "dest_track_id": "str"}, preconditions=[{"type": "target_visible"}], success=[{"type": "placed"}]),
            SkillContract("stir", "Stir target with tool until condition", "learned", inputs={"tool_track_id": "str", "target_track_id": "str", "condition": "dict"}, preconditions=[{"type": "tool_held"}, {"type": "target_visible"}], success=[{"type": "condition_met"}], safety={"max_duration_s": 120, "monitor_condition": True}, tags=["cooking", "emote", "manipulation"]),
            SkillContract("wave", "Expressive greeting emote", "emote", inputs={"hand": "str"}, preconditions=[{"type": "workspace_clear"}], success=[{"type": "gesture_done"}], safety={"max_duration_s": 3, "no_contact": True}),
            SkillContract("nod", "Expressive acknowledgement emote", "emote", inputs={}, success=[{"type": "gesture_done"}], safety={"max_duration_s": 2, "no_contact": True}),
        ]
        return {d.name: d for d in defs}

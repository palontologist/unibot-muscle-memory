"""Typed mission/program schema for brain-first task execution.

On instruction, compile a mission: ordered subtasks with preconditions,
success predicates, skill binding hints, and condition monitors.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Any
import time


@dataclass
class Predicate:
    type: str
    args: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MissionStep:
    id: str
    skill: str
    target: str = ""
    dest: str | None = None
    tool: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    preconditions: list[Predicate] = field(default_factory=list)
    success: list[Predicate] = field(default_factory=list)
    condition: dict[str, Any] | None = None
    timeout_s: float = 120.0
    status: str = "pending"  # pending|active|done|blocked|failed|skipped
    retries: int = 0
    max_retries: int = 2

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["preconditions"] = [p.to_dict() if isinstance(p, Predicate) else p for p in self.preconditions]
        d["success"] = [p.to_dict() if isinstance(p, Predicate) else p for p in self.success]
        return d


@dataclass
class MissionProgram:
    mission_id: str
    instruction: str
    task: str | None
    created_ms: float
    steps: list[MissionStep] = field(default_factory=list)
    status: str = "active"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mission_id": self.mission_id,
            "instruction": self.instruction,
            "task": self.task,
            "created_ms": self.created_ms,
            "status": self.status,
            "steps": [s.to_dict() for s in self.steps],
            "metadata": self.metadata,
        }

    def current_step(self) -> MissionStep | None:
        for s in self.steps:
            if s.status in ("pending", "active", "blocked"):
                return s
        return None


def _pred(t: str, **args) -> Predicate:
    desc = args.pop("description", t)
    return Predicate(type=t, args=args, description=desc)


def compile_mission(instruction: str, task: str | None = None, subgoals: list[Any] | None = None) -> MissionProgram:
    now = time.time() * 1000
    mid = f"mission:{int(now)}"
    steps: list[MissionStep] = []
    for i, g in enumerate(subgoals or []):
        gd = g.to_dict() if hasattr(g, "to_dict") else dict(g)
        gtype = str(gd.get("type") or "do").lower()
        target = str(gd.get("target") or "")
        dest = gd.get("dest")
        cond = gd.get("condition") if isinstance(gd.get("condition"), dict) else None
        skill = {"pick": "grasp", "grab": "grasp", "locate": "find"}.get(gtype, gtype)
        pre = []
        suc = []
        if target:
            pre.append(_pred("target_visible", target=target, description=f"{target} visible"))
        if skill in {"grasp", "lift", "place", "pour", "stir", "mix"}:
            pre.append(_pred("robot_ready", description="robot in safe ready state"))
        if skill == "grasp":
            suc.append(_pred("held", target=target, description=f"{target} held/grasped"))
        elif skill == "place":
            suc.append(_pred("placed", target=target, dest=dest, description=f"{target} placed"))
        elif skill in {"find", "look_at"}:
            suc.append(_pred("detected", target=target, description=f"{target} detected"))
        elif cond and cond.get("type") == "until_color":
            suc.append(_pred("color_condition", target=target, key=cond.get("key", "brown_score"), threshold=cond.get("threshold"), description=cond.get("label", "color condition met")))
        elif cond:
            suc.append(_pred("condition_met", condition=cond, description=cond.get("label", "condition met")))
        else:
            suc.append(_pred("step_done", description="step completed"))
        steps.append(MissionStep(
            id=f"s{i}", skill=skill, target=target, dest=dest,
            params={"text": gd.get("text", ""), "gtype": gtype},
            preconditions=pre, success=suc, condition=cond,
            timeout_s=120.0 if cond else 30.0,
        ))
    if not steps:
        steps.append(MissionStep(id="s0", skill="scan", params={"text": instruction}, preconditions=[], success=[_pred("step_done")]))
    return MissionProgram(mission_id=mid, instruction=instruction, task=task, created_ms=now, steps=steps)

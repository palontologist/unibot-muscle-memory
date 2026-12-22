"""Active skill executor: consumes bound skill params + condition status.

The executor turns brain intent (bound skill) into a small, safe control state.
It does not replace learned engrams; it coordinates them with perception/conditions.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Any
import time


@dataclass
class SkillExecutionState:
    skill: str
    status: str  # idle|active|completed|blocked|failed
    ticks: int = 0
    started_ms: float = 0.0
    progress: float = 0.0
    target_track_id: str | None = None
    tool_track_id: str | None = None
    condition: dict[str, Any] | None = None
    message: str = ""
    control: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SkillExecutor:
    def __init__(self):
        self.active: SkillExecutionState | None = None
        self.history: list[dict[str, Any]] = []

    def reset(self):
        if self.active is not None:
            self.history.append({**self.active.to_dict(), "ended_ms": time.time() * 1000})
            self.history = self.history[-20:]
        self.active = None

    def step(self, bound_skill: dict[str, Any] | None, verify: dict[str, Any] | None = None, scene: Any = None) -> SkillExecutionState:
        now = time.time() * 1000
        if not bound_skill:
            if self.active is not None:
                self.reset()
            return SkillExecutionState(skill="none", status="idle")

        skill = str(bound_skill.get("skill") or "none")
        params = bound_skill.get("params") or {}
        cond = bound_skill.get("condition") if isinstance(bound_skill.get("condition"), dict) else None
        cond_status = bound_skill.get("condition_status") if isinstance(bound_skill.get("condition_status"), dict) else None
        if cond_status is None and isinstance(verify, dict):
            cs = ((verify.get("evidence") or {}).get("condition_status"))
            if isinstance(cs, dict):
                cond_status = cs

        target_track = params.get("target_track_id")
        tool_track = params.get("tool_track_id")

        same = (
            self.active is not None
            and self.active.skill == skill
            and self.active.target_track_id == target_track
            and self.active.tool_track_id == tool_track
            and (self.active.condition or {}).get("type") == (cond or {}).get("type")
            and (self.active.condition or {}).get("label") == (cond or {}).get("label")
        )
        if not same:
            self.reset()
            self.active = SkillExecutionState(
                skill=skill, status="active", ticks=0, started_ms=now,
                target_track_id=target_track, tool_track_id=tool_track, condition=cond,
            )

        st = self.active
        assert st is not None
        st.ticks += 1
        st.target_track_id = target_track
        st.tool_track_id = tool_track
        st.condition = cond

        # condition-driven progress/completion
        done = bool(cond_status.get("done")) if isinstance(cond_status, dict) else False
        progress = cond_status.get("progress") if isinstance(cond_status, dict) else None
        if progress is None and isinstance(verify, dict):
            vstatus = verify.get("status")
            if vstatus == "success":
                progress, done = 1.0, True
            elif vstatus == "in_progress":
                progress = 0.5
        st.progress = float(max(0.0, min(1.0, progress if progress is not None else 0.0)))

        if done:
            st.status = "completed"
            st.message = "condition_satisfied"
            mode = "monitor_until_condition" if skill in {"stir", "mix", "wait"} or cond else "guided_skill"
            st.control = {"complete": True, "hold_arms": False, "mode": mode}
            return st

        # blocked if we need target/tool but don't have them
        needs_target = skill in {"reach", "grasp", "pick", "place", "stir", "mix", "pour", "look_at"}
        needs_tool = skill in {"stir", "mix", "pour"}
        if needs_target and not target_track:
            st.status = "blocked"
            st.message = "missing_target_track"
            st.control = {"hold_arms": False, "request_scan": True}
            return st
        if needs_tool and not tool_track:
            st.status = "blocked"
            st.message = "missing_tool_track"
            st.control = {"hold_arms": False, "request_scan": True}
            return st

        st.status = "active"
        st.message = "running"
        st.control = {
            "complete": False,
            "target_track_id": target_track,
            "tool_track_id": tool_track,
            "condition": cond,
            "progress": st.progress,
        }
        # For condition-monitored skills, keep control active; no hard override here.
        if skill in {"stir", "mix", "wait"}:
            st.control["mode"] = "monitor_until_condition"
        elif skill in {"reach", "grasp", "place", "pour"}:
            st.control["mode"] = "guided_skill"
        else:
            st.control["mode"] = "track"
        return st

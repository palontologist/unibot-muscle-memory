"""Per-task subgoal/scoring monitors.

Tracks evaluator-aligned stages (e.g. PackPhone: tray in box, phone on tray,
box closed) using available runtime signals so progress is observable and can
drive coordination.

Signals are layered (blind-aware):
- proprio/contact/phase signs from the router & supervisor (always available)
- optional task-state/vision cues from observations (when provided)

Heuristic by default (cycle_release): count completed verified-grasp -> release
cycles in order as stage achievements. This works without vision but is
approximate; vision-based detectors can supply explicit stage confirmations via
obs["observation.task_state"] / obs["subgoals"].
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class StageState:
    id: str
    name: str
    points: int
    order: int
    status: str = "not_started"  # not_started | in_progress | achieved
    confidence: float = 0.0
    achieved_step: int | None = None
    evidence: str | None = None


class TaskSubgoalMonitor:
    def __init__(self, task: str, spec: dict, brain_dir: Path):
        self.task = task
        self.spec = spec or {}
        self.brain_dir = brain_dir
        stages = sorted(self.spec.get("stages", []), key=lambda s: s.get("order", 0))
        self.stages: list[StageState] = [
            StageState(
                id=s.get("id", f"stage_{i+1}"),
                name=s.get("name", s.get("id", f"stage_{i+1}")),
                points=int(s.get("points", 0)),
                order=int(s.get("order", i + 1)),
            )
            for i, s in enumerate(stages)
        ]
        self._idx = 0  # next stage to achieve (ordered)
        self._prev_sign: str | None = None
        self._prev_phase: int | None = None
        self._cycle_releases: int = 0
        self._had_verified_since_release: bool = False
        self._steps: int = 0

    @classmethod
    def load(cls, brain_dir: Path, task: str | None) -> "TaskSubgoalMonitor | None":
        if not task:
            return None
        for p in [
            brain_dir / "tasks" / task / "scoring.json",
            brain_dir / "tasks" / task / "monitor.json",
        ]:
            try:
                if p.exists():
                    spec = json.loads(p.read_text())
                    if isinstance(spec, dict) and spec.get("stages"):
                        return cls(task, spec, brain_dir)
            except Exception:
                continue
        return None

    def _mark_in_progress(self) -> None:
        if self._idx < len(self.stages) and self.stages[self._idx].status == "not_started":
            self.stages[self._idx].status = "in_progress"
            self.stages[self._idx].confidence = max(self.stages[self._idx].confidence, 0.2)

    def _achieve(self, step: int, evidence: str, confidence: float = 0.7) -> None:
        if self._idx >= len(self.stages):
            return
        st = self.stages[self._idx]
        st.status = "achieved"
        st.confidence = float(confidence)
        st.achieved_step = int(step)
        st.evidence = evidence
        self._idx += 1
        self._mark_in_progress()

    def _apply_explicit(self, obs: dict, step: int) -> bool:
        """Honor explicit stage confirmations if provided by perception/tools."""
        payload = obs.get("observation.task_state") or obs.get("subgoals") or obs.get("task_state")
        if not isinstance(payload, dict):
            return False
        achieved = payload.get("achieved") or payload.get("completed") or []
        changed = False
        if isinstance(achieved, (list, tuple, set)):
            achieved_set = set(achieved)
            for i, st in enumerate(self.stages):
                if st.status != "achieved" and (st.id in achieved_set or st.name in achieved_set or (i + 1) in achieved_set):
                    # achieve in order up to this stage
                    while self._idx <= i and self._idx < len(self.stages):
                        conf = 0.95
                        if isinstance(payload.get("confidence"), dict):
                            conf = float(payload["confidence"].get(self.stages[self._idx].id, conf))
                        self._achieve(step, "explicit", conf)
                        changed = True
        return changed

    def update(self, obs: dict, info: dict, step: int) -> dict:
        self._steps = step
        if self.stages and self._idx < len(self.stages):
            self._mark_in_progress()

        # Prefer explicit vision/perception confirmations when present.
        self._apply_explicit(obs, step)

        sign = info.get("sign")
        phase = info.get("phase")
        # Track verified grasp evidence within a cycle.
        if sign == "CONTACT_VERIFIED" or phase == 1:
            self._had_verified_since_release = True

        # Heuristic: a completed cycle is a transition into/through release/place
        # after verified contact. Also count falling edge out of CONTACT_VERIFIED.
        released_now = (sign == "PLACE_AND_RELEASE" or phase == 2)
        released_edge = released_now and self._prev_sign != "PLACE_AND_RELEASE"
        verified_fall = (self._prev_sign == "CONTACT_VERIFIED" and sign != "CONTACT_VERIFIED")
        explicit_only = bool(self.spec.get("explicit_only"))
        if self._had_verified_since_release and (released_edge or (verified_fall and sign == "PRE_CONTACT")):
            self._cycle_releases += 1
            self._had_verified_since_release = False
            # Map each completed cycle to the next ordered scored stage (heuristic).
            if self._idx < len(self.stages) and not explicit_only:
                self._achieve(step, f"cycle_release:{self._cycle_releases}", 0.65)

        # Also allow a strong late-episode completion hint: if in final release
        # dwell on last stage, keep it in progress with higher confidence.
        if self._idx < len(self.stages) and not explicit_only:
            st = self.stages[self._idx]
            if st.status == "in_progress" and released_now:
                st.confidence = max(st.confidence, 0.5)

        self._prev_sign = sign
        self._prev_phase = phase
        return self.summary()

    def summary(self) -> dict:
        achieved_points = sum(s.points for s in self.stages if s.status == "achieved")
        total = sum(s.points for s in self.stages) or int(self.spec.get("total_points", 0) or 0)
        return {
            "task": self.task,
            "total_points": total,
            "achieved_points": achieved_points,
            "all_achieved": all(s.status == "achieved" for s in self.stages) if self.stages else False,
            "cycle_releases": self._cycle_releases,
            "stages": [
                {
                    "id": s.id,
                    "name": s.name,
                    "points": s.points,
                    "status": s.status,
                    "confidence": round(float(s.confidence), 3),
                    "achieved_step": s.achieved_step,
                    "evidence": s.evidence,
                }
                for s in self.stages
            ],
        }

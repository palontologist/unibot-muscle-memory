"""Simple runtime planner: instruction -> subgoals/steps.

Rule-based MVP; can be replaced by VLM-backed planner behind a flag.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class Subgoal:
    id: str
    type: str
    target: str
    dest: str | None = None
    text: str = ""
    status: str = "pending"
    condition: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SimplePlanner:
    def parse(self, instruction: str) -> list[Subgoal]:
        text = (instruction or "").strip()
        if not text:
            return []
        # Split by common delimiters; keep simple.
        parts = re.split(r"[.;\n]| then | and then ", text, flags=re.I)
        goals: list[Subgoal] = []
        for i, p in enumerate(parts):
            p = p.strip(" .")
            if not p:
                continue
            low = p.lower()
            gtype = "do"
            for k in ["pick", "grasp", "grab", "place", "put", "move", "open", "close", "press", "push", "find", "locate", "stir", "mix", "pour", "wait"]:
                if re.search(rf"\b{k}\b", low):
                    gtype = "pick" if k in ("pick", "grasp", "grab") else k
                    break
            target = self._extract_target(low)
            dest = self._extract_dest(low)
            cond = self._extract_condition(low, target)
            goals.append(Subgoal(id=f"g{i}", type=gtype, target=target, dest=dest, text=p, condition=cond))
        if not goals:
            goals.append(Subgoal(id="g0", type="do", target=self._extract_target(text.lower()), text=text))
        # Optional VLM fallback (disabled by default, timeout-guarded).
        try:
            from .vlm_fallback import maybe_vlm_plan
            v = maybe_vlm_plan(text, scene=None)
            if v:
                out = []
                for i, g in enumerate(v[:8]):
                    if not isinstance(g, dict):
                        continue
                    out.append(Subgoal(
                        id=str(g.get("id", f"g{i}")),
                        type=str(g.get("type", "do")),
                        target=str(g.get("target", "")),
                        dest=g.get("dest"),
                        text=str(g.get("text", text)),
                        status=str(g.get("status", "pending")),
                        condition=g.get("condition") if isinstance(g.get("condition"), dict) else None,
                    ))
                if out:
                    return out
        except Exception:
            pass
        return goals

    @staticmethod
    def _extract_target(text: str) -> str:
        # naive noun extraction
        m = re.search(r"(?:pick up|pick|grasp|grab|place|put|move|find|locate|open|close|press|push|stir|mix|pour|wait for)\s+(?:the\s+)?([a-zA-Z -]{2,40})", text)
        if m:
            t = m.group(1)
            t = re.split(r"\b(?:into|onto|on|in|to|from|with|until)\b", t)[0].strip()
            return t
        words = re.findall(r"[a-zA-Z]{3,}", text)
        return words[-1] if words else ""

    @staticmethod
    def _extract_dest(text: str) -> str | None:
        m = re.search(r"\b(?:into|onto|in|on|to)\s+(?:the\s+)?([a-zA-Z -]{2,40})", text)
        if m:
            return re.split(r"\b(?:until|for)\b", m.group(1))[0].strip()
        return None

    @staticmethod
    def _extract_condition(text: str, target: str) -> dict[str, Any] | None:
        # "until brown/golden/cooked/..." -> color/state condition
        m = re.search(r"\buntil\s+(?:it(?:'s| is)?\s+)?([a-zA-Z _-]{2,30})", text)
        if not m:
            return None
        raw = m.group(1).strip().lower()
        raw = re.split(r"[.,;]", raw)[0].strip()
        color_words = {
            "brown": ("brown_score", 0.55),
            "browned": ("brown_score", 0.55),
            "golden": ("brown_score", 0.45),
            "dark": ("brown_score", 0.7),
        }
        for w, (key, thr) in color_words.items():
            if w in raw:
                return {"type": "until_color", "target": target, "key": key, "threshold": thr, "stable_for": 5, "label": raw}
        if any(w in raw for w in ["visible", "seen", "found", "detected"]):
            return {"type": "until_visible", "target": target, "label": raw}
        if any(w in raw for w in ["near", "close", "there"]):
            return {"type": "until_near", "target": target, "label": raw}
        # generic condition - brain/verifier can treat as unknown/timeout-guarded
        return {"type": "until_condition", "target": target, "label": raw}

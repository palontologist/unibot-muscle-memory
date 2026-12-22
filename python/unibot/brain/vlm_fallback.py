"""Optional VLM fallback hooks (planner/verifier). Disabled by default.

Enable with env vars and provide a command that reads JSON stdin and returns JSON stdout.
All calls are timeout-guarded and fail-open.
"""
from __future__ import annotations

import json
import os
import subprocess
from typing import Any


def _run_json_cmd(cmd: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any] | None:
    if not cmd:
        return None
    try:
        proc = subprocess.run(
            cmd, shell=True, input=json.dumps(payload).encode("utf-8"),
            capture_output=True, timeout=timeout_s, check=False,
        )
        if proc.returncode != 0:
            return None
        out = proc.stdout.decode("utf-8", errors="ignore").strip()
        if not out:
            return None
        data = json.loads(out)
        return data if isinstance(data, dict) else {"result": data}
    except Exception:
        return None


def maybe_vlm_plan(instruction: str, scene: dict[str, Any] | None = None) -> list[dict[str, Any]] | None:
    if os.environ.get("UNIBOT_VLM_PLANNER", "0") not in ("1", "true", "True"):
        return None
    cmd = os.environ.get("UNIBOT_VLM_PLANNER_CMD", "").strip()
    timeout_s = float(os.environ.get("UNIBOT_VLM_TIMEOUT_S", "4"))
    data = _run_json_cmd(cmd, {"instruction": instruction, "scene": scene or {}}, timeout_s)
    if not data:
        return None
    steps = data.get("subgoals") or data.get("steps")
    return steps if isinstance(steps, list) else None


def maybe_vlm_verify(goal: dict[str, Any], scene: dict[str, Any] | None = None) -> dict[str, Any] | None:
    if os.environ.get("UNIBOT_VLM_VERIFIER", "0") not in ("1", "true", "True"):
        return None
    cmd = os.environ.get("UNIBOT_VLM_VERIFIER_CMD", "").strip()
    timeout_s = float(os.environ.get("UNIBOT_VLM_TIMEOUT_S", "4"))
    data = _run_json_cmd(cmd, {"goal": goal, "scene": scene or {}}, timeout_s)
    if not data:
        return None
    if data.get("status") in {"success", "in_progress", "failed", "unknown"}:
        return data
    return None

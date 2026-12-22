"""Episode Flight Recorder: append-only per-episode logs of brain decisions.

Every `get_action` step appends one compact record: frame index, resolved task,
current phase, sensory sign, gripper commanded/measured openings, held widths,
model confidence, and phase-transition events. On `reset()` (episode boundary
from the evaluator) the buffer is flushed to:

    artifacts/unibot/brain/flights/<task>/<utc-timestamp>-ep<N>.jsonl

Recording is cheap (one small dict per step) and never raises into the control
path: a disk failure prints a warning and keeps serving.

At `frame_stride` camera frames can also be saved to disk (PNG) so the full
episode is watchable after the fact:

    artifacts/unibot/brain/flights/<task>/<utc-timestamp>-ep<N>/frames/cam_left_high/tNNNN.png
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FLIGHT_DIR = REPO_ROOT / "artifacts" / "unibot" / "brain" / "flights"


@dataclass
class FlightRecorder:
    root: Path = DEFAULT_FLIGHT_DIR
    enabled: bool = True
    max_steps: int = 200_000
    frame_stride: int = 1   # save one camera frame every `frame_stride` steps
    record_images: bool = True

    _task: str | None = field(default=None, init=False)
    _instruction: str | None = field(default=None, init=False)
    _records: list = field(default_factory=list, init=False)
    _episodes: int = field(default=0, init=False)
    _step: int = field(default=0, init=False)
    _t0: float = field(default_factory=time.time, init=False)
    _frame_dir: Path | None = field(default=None, init=False)
    _frame_step: int = field(default=0, init=False)

    def start_episode(self, task: str | None, instruction: str | None) -> None:
        self._task = task
        self._instruction = instruction
        self._records.clear()
        self._step = 0
        self._t0 = time.time()
        self._frame_dir = None
        self._frame_step = 0

    def log(
        self,
        phase: int,
        sign: str,
        left_cmd: float,
        left_meas: float,
        right_cmd: float,
        right_meas: float,
        left_width: float | None,
        right_width: float | None,
        confidence: float,
        model: str,
        intervened: bool = False,
        frame_paths: dict[str, str] | None = None,
        state16=None,
        action0=None,
        subgoals: dict | None = None,
        meta: dict | None = None,
    ) -> None:
        if not self.enabled or len(self._records) >= self.max_steps:
            return
        rec = {
            "t": self._step,
            "ms": round((time.time() - self._t0) * 1000, 1),
            "ph": phase,
            "sign": sign,
            "lcmd": round(float(left_cmd), 4),
            "lmeas": round(float(left_meas), 4),
            "rcmd": round(float(right_cmd), 4),
            "rmeas": round(float(right_meas), 4),
            "lw": None if left_width is None else round(float(left_width), 4),
            "rw": None if right_width is None else round(float(right_width), 4),
            "conf": round(float(confidence), 4),
            "model": model,
            "itv": bool(intervened),
            "frames": frame_paths or {},
        }
        # compact BC hints for future vision phase-0 training (fail-open)
        try:
            if state16 is not None:
                rec["s16"] = [round(float(x), 5) for x in np.asarray(state16).reshape(-1)[:16]]
            if action0 is not None:
                rec["a0"] = [round(float(x), 5) for x in np.asarray(action0).reshape(-1)[:16]]
        except Exception:
            pass
        if subgoals:
            try:
                rec["subgoals"] = {
                    "achieved_points": subgoals.get("achieved_points"),
                    "total_points": subgoals.get("total_points"),
                    "stages": [
                        {
                            "id": s.get("id"),
                            "status": s.get("status"),
                            "confidence": s.get("confidence"),
                        }
                        for s in (subgoals.get("stages") or [])
                    ],
                }
            except Exception:
                pass
        if meta:
            try:
                rec["meta"] = meta
            except Exception:
                pass
        self._records.append(rec)
        self._step += 1

    def save_frame(self, obs: dict, cam_key: str) -> str | None:
        """Save one camera frame from `obs` to the current episode dir.

        Returns the relative path (or None when recording is off / no key).
        """
        if not self.enabled or not self.record_images or self._frame_dir is None:
            return None
        arr = obs.get(cam_key)
        if arr is None:
            return None
        arr = np.asarray(arr)
        while arr.ndim > 3:
            arr = arr[-1]
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[-1] == 3:
            from PIL import Image
            img = Image.fromarray(arr, mode="RGB")
        else:
            return None
        fname = f"{cam_key.split('.')[-1]}/t{self._frame_step:05d}.png"
        path = self._frame_dir / fname
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            img.save(path, optimize=True)
            self._frame_step += 1
            return str(fname)
        except OSError as e:
            print(f"[flight-recorder] frame save failed: {e}", flush=True)
            return None

    def flush(self) -> Path | None:
        """Write the buffered episode to disk; returns the file path or None."""
        if not self.enabled or not self._records:
            return None
        self._episodes += 1
        task = (self._task or "unresolved").replace("/", "_")
        d = self.root / task
        try:
            d.mkdir(parents=True, exist_ok=True)
            name = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(self._t0))
            path = d / f"{name}-ep{self._episodes:04d}.jsonl"
            header = {
                "task": self._task,
                "instruction": self._instruction,
                "steps": len(self._records),
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self._t0)),
                "frame_stride": self.frame_stride,
                "frames_dir": name + "-frames",
            }
            with open(path, "w") as f:
                f.write(json.dumps(header) + "\n")
                for r in self._records:
                    f.write(json.dumps(r) + "\n")
            self._records.clear()
            self._step = 0
            self._t0 = time.time()
            return path
        except OSError as e:  # never break the control loop over logging
            print(f"[flight-recorder] flush failed: {e}", flush=True)
            self._records.clear()
            return None

    def begin_frames(self, task: str | None) -> None:
        """Create the per-episode frames dir once a frame will be saved."""
        if not self.enabled or not self.record_images or self._frame_dir is not None:
            return
        t = (task or "unresolved").replace("/", "_")
        d = self.root / t
        try:
            d.mkdir(parents=True, exist_ok=True)
            name = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(self._t0))
            self._frame_dir = d / (name + "-frames")
            self._frame_dir.mkdir(parents=True, exist_ok=True)
            self._frame_step = 0
        except OSError:
            self._frame_dir = None

    @property
    def episodes_written(self) -> int:
        return self._episodes

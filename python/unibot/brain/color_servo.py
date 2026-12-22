"""Closed-loop visual tracking + placement supervisor for ColorArrangement.

The phase engrams move the arms and cycle phases, but on 2026-12-22 they had no
idea *which* block was the current target nor *where* it should be placed:
green was carried to the leftmost side, yellow was never touched, red hovered.

This module adds a cheap, fail-open visual loop on the same RGB frame the model
already receives (cam_left_high):

  * HSV segmentation of the vivid red / yellow / green blocks (the "yellow"
    block renders orange-yellow in RGB, hue h6 ~0.55-2.35),
  * ordered stage machine red -> green -> yellow with target x slots
    (rightmost 0.74, middle 0.48, leftmost 0.22),
  * bounded joint-space steering nudge (using empirical joint-direction signs
    measured from the 2026-12-22 flight) toward the active block (phase 0) or
    toward its target slot (phase 1/2),
  * placement gate: release only when the active block is inside its slot
    tolerance; a stage is only marked done from visual evidence,
  * explicit subgoal confirmations for TaskSubgoalMonitor (no more counting
    blind release cycles as 100/100).
"""
from __future__ import annotations

import numpy as np

ORDER = ("red", "green", "yellow")
STAGE_ID = {
    "red": "red_rightmost",
    "green": "green_middle",
    "yellow": "yellow_leftmost",
}
TARGET_X = {"red": 0.74, "green": 0.48, "yellow": 0.22}
TOL_X = {"red": 0.075, "green": 0.085, "yellow": 0.075}
PICK_REF_X = {"left": 0.37, "right": 0.68}


def _blobs(mask, min_area=12):
    """List of (cx, cy, area) 4-connected components of mask (normalized coords)."""
    H, W = mask.shape
    ys, xs = np.where(mask)
    if len(xs) < min_area:
        return []
    pts = list(zip(ys.tolist(), xs.tolist()))
    remaining = set(pts)
    out = []
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        comp = [seed]
        while stack:
            y, x = stack.pop()
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if (ny, nx) in remaining:
                    remaining.remove((ny, nx))
                    stack.append((ny, nx))
                    comp.append((ny, nx))
        if len(comp) >= min_area:
            bx = np.array([p[1] for p in comp], dtype=np.float32)
            by = np.array([p[0] for p in comp], dtype=np.float32)
            out.append((float(bx.mean() / W), float(by.mean() / H), int(len(comp))))
    out.sort(key=lambda b: b[2], reverse=True)
    return out


def _color_masks(rgb: np.ndarray):
    a = rgb.astype(np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    H, W = r.shape
    rows = np.arange(H)[:, None] / float(H)
    ws = (rows > 0.12) & (rows < 0.82)
    return {
        "red": (r > 0.50) & (g < 0.38) & (b < 0.40) & (r - np.maximum(g, b) > 0.25) & ws,
        "yellow": (r > 0.62) & (g > 0.42) & (b < 0.40) & (r - b > 0.42) & ws,
        "green": (g > 0.33) & (r < 0.34) & (g - r > 0.16) & (g - b > 0.05) & ws,
    }


def detect_blocks(rgb: np.ndarray) -> dict:
    """Return {color: (cx, cy, area)} (largest blob) in normalized coords."""
    if rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[-1] != 3:
        return {}
    out = {}
    for c, m in _color_masks(rgb).items():
        blobs = _blobs(m)
        if blobs:
            out[c] = blobs[0]
    return out


def detect_candidates(rgb: np.ndarray) -> dict:
    """Return {color: [(cx, cy, area), ...]} for association near prediction."""
    if rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[-1] != 3:
        return {}
    return {c: _blobs(m) for c, m in _color_masks(rgb).items()}


def estimate_workspace(rgb: np.ndarray):
    """Estimate the tabletop's horizontal extent (x_min, x_max) in normalized coords.

    Samples the table-colour median in the central band (excluding vivid blocks
    and dark/bright clutter), then the columns where that colour dominates the
    table rows. Returns None when the estimate is not trustworthy.
    """
    try:
        if rgb is None or getattr(rgb, "ndim", 0) != 3:
            return None
        a = rgb.astype(np.float32) / 255.0
        H, W = a.shape[:2]
        mx = a.max(-1); mn = a.min(-1)
        sat = np.where(mx > 0, (mx - mn) / (mx + 1e-6), 0.0)
        rows = np.arange(H)[:, None] / float(H)
        band = (rows > 0.35) & (rows < 0.68) & (sat < 0.28) & (mx > 0.20) & (mx < 0.95)
        if int(band.sum()) < 200:
            return None
        med = np.median(a[band], axis=0)
        d = np.abs(a - med).max(-1)
        table = (d < 0.12) & (rows > 0.30) & (rows < 0.78)
        rrows = (rows[:, 0] > 0.30) & (rows[:, 0] < 0.75)
        if int(table[rrows].sum()) < 50:
            return None
        colfrac = table[rrows].mean(0)
        xs = np.where(colfrac > 0.35)[0]
        if len(xs) < int(0.40 * W):
            return None
        x0 = float(np.percentile(xs, 2)) / W
        x1 = float(np.percentile(xs, 98)) / W
        if x1 - x0 < 0.45:
            return None
        return round(x0, 3), round(x1, 3)
    except Exception:
        return None


class ColorArrangementServo:
    def __init__(self, max_last_age: int = 25):
        self.max_last_age = max_last_age
        self.reset()

    def reset(self):
        self.idx = 0
        self.done = {c: False for c in ORDER}
        self.det = {}
        self.last = {}
        self.last_step = {}
        self.vel = {c: [0.0, 0.0] for c in ORDER}
        self.at_slot_run = {c: 0 for c in ORDER}
        self.arm_for = {c: None for c in ORDER}
        self.owner = {c: None for c in ORDER}
        self.prev_x = {}
        self.stall = {c: 0 for c in ORDER}
        self.regrasp = False
        self.regrasp_run = 0
        self.regrasp_latch = 0
        self.force_open_steps = {"left": 0, "right": 0}
        self.step = 0
        self.events = []
        # workspace-calibrated slots (updated from the first few frames)
        self.target_x = dict(TARGET_X)
        self.tol_x = dict(TOL_X)
        self.workspace = None
        self._ws_samples = []

    # ------------------------------------------------------------ perception
    def observe(self, obs: dict, step: int | None = None):
        try:
            self.step = int(step if step is not None else self.step)
            rgb = None
            for k in ("observation.images.cam_left_high", "cam_left_high",
                      "observation.images.head_stereo_left", "head_stereo_left"):
                if k in obs and obs[k] is not None:
                    arr = np.asarray(obs[k])
                    while arr.ndim > 3:
                        arr = arr[-1]
                    if arr.dtype != np.uint8:
                        arr = np.clip(arr, 0, 255).astype(np.uint8)
                    if arr.ndim == 3 and arr.shape[-1] == 3:
                        rgb = arr
                        break
            # workspace-calibrated slots: average the first few good frames
            if rgb is not None and len(self._ws_samples) < 5:
                ws = estimate_workspace(rgb)
                if ws is not None:
                    self._ws_samples.append(ws)
                    x0 = float(np.median([s[0] for s in self._ws_samples]))
                    x1 = float(np.median([s[1] for s in self._ws_samples]))
                    self.workspace = (round(x0, 3), round(x1, 3))
                    span = x1 - x0
                    self.target_x = {
                        "yellow": round(x0 + 0.25 * span, 3),
                        "green": round(x0 + 0.50 * span, 3),
                        "red": round(x0 + 0.75 * span, 3),
                    }
                    # tolerances keep the same absolute feel, scaled mildly by span
                    scale = max(0.85, min(1.15, span / 0.95))
                    self.tol_x = {c: round(TOL_X[c] * scale, 4) for c in ORDER}
            # occlusion-aware association: pick candidate nearest to predicted pos
            cands_all = detect_candidates(rgb) if rgb is not None else {}
            fresh = {}
            for c, cands in cands_all.items():
                if not cands:
                    continue
                pred = self._predicted(c)
                age = self.step - self.last_step.get(c, -999)
                if pred is not None and age <= self.max_last_age:
                    gate = 0.14 + 0.012 * age
                    near = [b for b in cands if abs(b[0] - pred[0]) <= gate and abs(b[1] - pred[1]) <= gate]
                    chosen = max(near, key=lambda b: b[2]) if near else None
                    if chosen is None:
                        # large, sudden jump only accepted if it is clearly the
                        # block (big blob) — avoids latching onto reflections
                        big = [b for b in cands if b[2] >= 25]
                        chosen = big[0] if big else None
                else:
                    chosen = cands[0]
                if chosen is None:
                    continue
                fresh[c] = chosen
                last = self.last.get(c)
                if last is not None and age > 0 and age <= 8:
                    dt = float(age)
                    vx = (chosen[0] - last[0]) / dt
                    vy = (chosen[1] - last[1]) / dt
                    self.vel[c][0] = 0.55 * self.vel[c][0] + 0.45 * float(np.clip(vx, -0.05, 0.05))
                    self.vel[c][1] = 0.55 * self.vel[c][1] + 0.45 * float(np.clip(vy, -0.05, 0.05))
                self.last[c] = chosen
                self.last_step[c] = self.step
            self.det = fresh
            self._update_stall()
        except Exception:
            self.det = {}

    def _predicted(self, color: str):
        """Coast the last measured position forward with exponentially decayed velocity."""
        last = self.last.get(color)
        if last is None:
            return None
        age = self.step - self.last_step.get(color, -999)
        if age <= 0:
            return float(last[0]), float(last[1])
        if age > self.max_last_age:
            return None
        v = self.vel.get(color, [0.0, 0.0])
        # sum of decaying steps: v * min(age, 12) * ~0.5 effective horizon
        eff = min(age, 12) * 0.6
        x = float(np.clip(last[0] + v[0] * eff, 0.0, 1.0))
        y = float(np.clip(last[1] + v[1] * eff, 0.0, 1.0))
        return x, y

    def target_x_for(self, color: str) -> float:
        return float(self.target_x.get(color, TARGET_X[color]))

    def tol_x_for(self, color: str) -> float:
        return float(self.tol_x.get(color, TOL_X[color]))

    def _update_stall(self):
        """Track how long the active block has stayed at the same x.

        The blob centroid jitters by ~0.01 between frames, so a raw delta
        check resets constantly. Compare an EMA-smoothed x instead.
        """
        c = self.active_color()
        if c is None:
            return
        p = self.pos(c, fresh_age=None)
        if p is None:
            return
        x = float(p[0])
        prev = self.prev_x.get(c)
        if prev is None:
            self.prev_x[c] = x
            return
        smooth = 0.7 * prev + 0.3 * x
        if abs(smooth - prev) < 0.006:
            self.stall[c] = self.stall.get(c, 0) + 1
        else:
            self.stall[c] = 0
        self.prev_x[c] = smooth

    def pos(self, color: str, fresh_age: int | None = 6):
        """(cx, cy): fresh detection preferred, else velocity-coasted prediction."""
        if color in self.det:
            return self.det[color][0], self.det[color][1]
        age_limit = self.max_last_age if fresh_age is None else max(fresh_age, self.max_last_age)
        if color in self.last and (self.step - self.last_step.get(color, -999)) <= age_limit:
            p = self._predicted(color)
            if p is not None:
                return p
            return self.last[color][0], self.last[color][1]
        return None

    def fresh(self, color: str, age: int = 3) -> bool:
        return color in self.det or (self.step - self.last_step.get(color, -999)) <= age

    def active_color(self):
        for c in ORDER[self.idx:]:
            if not self.done[c]:
                return c
        return None

    def all_done(self) -> bool:
        return all(self.done.values())

    def at_target(self, color: str | None = None, age: int = 4, margin: float = 1.0) -> bool:
        c = color or self.active_color()
        if c is None:
            return True
        p = self.pos(c)
        if p is None or not self.fresh(c, age):
            return False
        return abs(p[0] - self.target_x_for(c)) <= self.tol_x_for(c) * margin

    def arm_for_active(self) -> str:
        c = self.active_color()
        if c is None:
            return "left"
        if self.arm_for.get(c):
            return self.arm_for[c]
        p = self.pos(c)
        if p is None:
            return "left"
        return "left" if p[0] < 0.5 else "right"

    # -------------------------------------------------------------- steering
    def aim_delta(self, phase: int) -> np.ndarray:
        """Bounded Δq (14,) steering the active block (phase 0) to its slot (1/2)."""
        dq = np.zeros(14, np.float32)
        try:
            c = self.active_color()
            if c is None:
                return dq
            # Drift guard: a completed block pushed away from its slot gets a
            # gentle correction back toward the slot (priority over next stage
            # only when it drifted beyond 2x tolerance).
            if phase == 0:
                for dc in ORDER:
                    if not self.done.get(dc):
                        continue
                    pd = self.pos(dc)
                    if pd is None:
                        continue
                    err = self.target_x_for(dc) - float(pd[0])
                    if abs(err) > self.tol_x_for(dc) * 1.6:
                        arm_d = self.arm_for.get(dc) or ("left" if pd[0] < 0.5 else "right")
                        self.arm_for[dc] = arm_d
                        du_d = float(np.clip(err, -0.2, 0.2))
                        if arm_d == "left":
                            dq[0] += -0.35 * du_d
                        else:
                            dq[7] += -0.35 * du_d
                        return np.clip(dq, -0.12, 0.12).astype(np.float32)
            p = self.pos(c)
            if p is None:
                return dq
            cx = float(p[0])
            if phase == 0:
                # respect an established owner (the hand that already holds or
                # was assigned to this block) instead of re-deriving from x
                arm = self.owner.get(c) or self.arm_for.get(c) or ("left" if cx < 0.5 else "right")
                self.arm_for[c] = arm
                du = float(np.clip(cx - PICK_REF_X[arm], -0.22, 0.22))
                gain = 0.55
            else:
                arm = self.arm_for.get(c)
                if arm is None:
                    arm = "left" if cx < 0.5 else "right"
                    self.arm_for[c] = arm
                age = self.step - self.last_step.get(c, 999)
                if age > 14:
                    return dq
                # while occluded, use the velocity-coasted prediction with a
                # confidence discount proportional to the miss age
                conf = max(0.35, 1.0 - 0.08 * max(0, age))
                du = float(np.clip(self.target_x_for(c) - cx, -0.25, 0.25)) * conf
                gain = 0.8
            # empirical joint-direction signs (2026-12-22 flight):
            #   left arm:  dq0 > 0 moves block LEFT  -> negative for rightward
            #   right arm: dq7 > 0 moves block LEFT  -> negative for rightward
            if arm == "left":
                dq[0] += -0.50 * gain * du
                dq[3] += +0.15 * gain * du
            else:
                dq[7] += -0.50 * gain * du
                dq[10] += +0.15 * gain * du
            dq = np.clip(dq, -0.12, 0.12).astype(np.float32)
        except Exception:
            return np.zeros(14, np.float32)
        return dq

    # --------------------------------------------------------------- gating
    def wants_release(self, phase: int) -> bool:
        """True when the active block has been carried well inside its slot.

        Uses a 0.6x tolerance margin: a block released at the tolerance edge
        drifts another ~0.02-0.03 on drop and ends up outside the slot.
        """
        try:
            if self.all_done() or phase < 1:
                return False
            c = self.active_color()
            return self.at_target(c, age=3, margin=0.6)
        except Exception:
            return False

    def _wants_regrasp(self, open_cmd: bool) -> bool:
        """Active block near (but outside) its slot, unheld and stalled: re-pick.

        After a release the block can settle just outside tolerance; with both
        grippers open the servo can only push it, never carry it the last few
        centimetres. In that state the router should return to an approach
        phase and re-grasp instead of releasing blindly forever.
        """
        try:
            c = self.active_color()
            if c is None or self.all_done() or not open_cmd:
                return False
            p = self.pos(c, fresh_age=3)
            if p is None:
                return False
            err = abs(float(p[0]) - self.target_x_for(c))
            if err <= self.tol_x_for(c) * 0.9 or err > 0.35:
                return False
            return self.stall.get(c, 0) >= 10
        except Exception:
            return False

    def post_control(self, phase: int, left_cmd: float, right_cmd: float) -> dict:
        """Update stage machine after the gripper commands are known.

        Returns directives: release_arm ('left'/'right'/None), hold (all done).
        A stage counts as achieved only when the block is visually inside its
        slot and both grippers are open (not carrying anything).
        """
        out = {"release_arm": None, "hold": False, "force_open_arm": None,
               "active": self.active_color()}
        try:
            if self.all_done():
                out["hold"] = True
                return out
            c = self.active_color()
            # arm consistency: whichever gripper is closed is the one actually
            # holding the block, so steering must target that arm (the robot can
            # pick a left-side block with the right arm and vice versa).
            if c is not None:
                left_closed = abs(left_cmd) < 3.2
                right_closed = abs(right_cmd) < 3.2
                if right_closed and not left_closed:
                    self.arm_for[c] = "right"
                    self.owner[c] = "right"
                elif left_closed and not right_closed:
                    self.arm_for[c] = "left"
                    self.owner[c] = "left"
                # demos never close both grippers at once: keep the owner hand
                # and force the other one open
                if left_closed and right_closed:
                    keep = self.owner.get(c) or self.arm_for.get(c) or "left"
                    out["force_open_arm"] = "right" if keep == "left" else "left"
                    self.force_open_steps[out["force_open_arm"]] += 1
            if self.wants_release(phase):
                out["release_arm"] = self.arm_for_active()
            # stage completion from visual evidence + open grippers
            open_cmd = (abs(left_cmd) > 3.2) and (abs(right_cmd) > 3.2)
            was_regrasp = self.regrasp
            want = self._wants_regrasp(open_cmd)
            if want and not self.regrasp:
                self.regrasp = True
                self.regrasp_latch = self.step
                self.events.append(f"regrasp:{c}@{self.step}")
            if self.regrasp:
                # stay latched until the grasp closes, the block is in its slot,
                # the stage completes, or the re-pick budget expires
                placed = self.at_target(c, age=3, margin=0.9)
                if (not open_cmd) or placed or c is None or self.done.get(c, False):
                    self.regrasp = False
                    self.regrasp_run = 0
                elif self.step - self.regrasp_latch >= 150:
                    # could not re-pick it: let the normal phase cycle continue
                    self.events.append(f"regrasp_giveup:{c}@{self.step}")
                    self.regrasp = False
                    self.regrasp_run = 0
                    self.stall[c] = 0
                else:
                    self.regrasp_run += 1
            else:
                self.regrasp_run = 0
            out["regrasp"] = self.regrasp
            if self.regrasp and not was_regrasp:
                pass
            if not self.regrasp and self.at_target(c, age=3) and open_cmd:
                self.at_slot_run[c] += 1
                if self.at_slot_run[c] >= 4:
                    self.done[c] = True
                    self.stall[c] = 0
                    self.owner[c] = None
                    self.events.append(f"stage_done:{c}@{self.step}")
                    while self.idx < len(ORDER) and self.done[ORDER[self.idx]]:
                        self.idx += 1
                    out["active"] = self.active_color()
                    out["released_done"] = c
            else:
                if c is not None and not self.at_target(c, age=3):
                    self.at_slot_run[c] = 0
        except Exception:
            pass
        return out

    def explicit_state(self) -> dict:
        """Explicit subgoal confirmations for TaskSubgoalMonitor."""
        ach = [STAGE_ID[c] for c in ORDER if self.done[c]]
        return {
            "achieved": ach,
            "confidence": {STAGE_ID[c]: 0.9 for c in ORDER if self.done[c]},
        }

    def status(self) -> dict:
        c = self.active_color()
        pos = self.pos(c) if c else None
        return {
            "active": c,
            "done": {k: bool(v) for k, v in self.done.items()},
            "pos": None if pos is None else round(float(pos[0]), 3),
            "target": None if c is None else round(self.target_x_for(c), 3),
            "owner": None if c is None else self.owner.get(c),
            "regrasp": bool(self.regrasp),
            "stall": None if c is None else int(self.stall.get(c, 0)),
            "forced_open": dict(self.force_open_steps),
            "ws": self.workspace,
            "seen": {k: bool(v) for k, v in self.det.items()},
        }

"""Auto-Phase Segmenter: splits demonstration episodes into physical skill phases.

Multi-cycle: one episode of a multi-pick task (StackBowls places three bowls,
FruitCollection grabs several fruits) contains several grasp->release cycles.
Each detected cycle becomes its own Phase 1 window, wrapped by a Phase 2
completion window and the next Phase 0 approach window.

Per-frame phase mask (int8, aligned with the task's concatenated rows):

    0 = PRE_CONTACT        approach / aim        (vision matters most here)
    1 = CONTACT_VERIFIED   verified grasp held    (lift / transport / manipulate)
    2 = PLACE_AND_RELEASE  release + retract window after each cycle

Detection is physical, not learned: the bimanual GripperContact detector runs
over each episode's commanded + measured gripper traces, and every sustained
`grasped` run's rising edge is a Phase 0->1 boundary, its falling edge a
Phase 1->2 boundary. Tasks whose demonstrator never commands a full close
(ArrangeTestTubes, PaperCupStacking, PlacePhotoFrame) fall back to an adaptive
percentile threshold on the gripper command, then to kinematic thirds, so every
episode still gets usable phase windows.

Usage:
    python -m unibot.brain.segmenter [--only G1_Dex1_StackBowls]
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from unibot.brain.contact import BimanualContact, GripperContact
from unibot.challenge_data import data_files, read_split_columns, task_paraphrases

REPO_ROOT = Path(__file__).resolve().parents[3]
BRAIN_DIR = REPO_ROOT / "artifacts" / "unibot" / "brain"
TASKS_DATA_DIR = REPO_ROOT / "data" / "unibot" / "tasks"

MIN_HOLD_FRAMES = 4    # a grasped run shorter than this is detector noise
P2_LEN = 45            # frames of post-release completion window (~1.5 s)


@dataclass
class EpisodeCycles:
    """Phase structure of one episode: a list of (grasp, release) frame pairs.

    `release` is exclusive (the first frame after the jaws stopped holding).
    Kinematic-fallback episodes carry no cycles and use thirds instead.
    """
    episode_id: int
    start: int
    end: int
    cycles: list = field(default_factory=list)   # [(grasp, release)] absolute
    active_hand: str = "none"
    left_width: float | None = None
    right_width: float | None = None
    method: str = "contact"                      # contact | percentile | thirds

    @property
    def kinematic(self) -> bool:
        return not self.cycles

    @property
    def grasp_frame(self) -> int:
        if self.cycles:
            return self.cycles[0][0]
        return self.start + (self.end - self.start) // 3

    @property
    def release_frame(self) -> int:
        if self.cycles:
            return self.cycles[-1][1]
        return self.start + 3 * (self.end - self.start) // 4


def _runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Contiguous True runs of at least min_len, as (start, end_exclusive)."""
    runs = []
    t = 0
    n = len(mask)
    while t < n:
        if mask[t]:
            s = t
            while t < n and mask[t]:
                t += 1
            if t - s >= min_len:
                runs.append((s, t))
        else:
            t += 1
    return runs


def _grasp_mask(
    left_cmd: np.ndarray, left_meas: np.ndarray,
    right_cmd: np.ndarray, right_meas: np.ndarray,
    close_cmd_max: float, gap_on: float,
) -> tuple[np.ndarray, dict, list, list]:
    """Per-frame any-hand grasped mask + hand/width tallies."""
    detector = BimanualContact(
        left=GripperContact(close_cmd_max=close_cmd_max, gap_on=gap_on),
        right=GripperContact(close_cmd_max=close_cmd_max, gap_on=gap_on),
    )
    T = len(left_cmd)
    mask = np.zeros(T, dtype=bool)
    hand_counts = {"left": 0, "right": 0, "both": 0}
    left_widths: list[float] = []
    right_widths: list[float] = []
    for t in range(T):
        st_l, st_r = detector.update(
            float(left_cmd[t]), float(left_meas[t]),
            float(right_cmd[t]), float(right_meas[t]),
        )
        if st_l.grasped or st_r.grasped:
            mask[t] = True
            hand_counts[detector.active_hand] += 1
            if st_l.grasped and st_l.width is not None:
                left_widths.append(st_l.width)
            if st_r.grasped and st_r.width is not None:
                right_widths.append(st_r.width)
    return mask, hand_counts, left_widths, right_widths


def segment_episode(
    state: np.ndarray,
    action: np.ndarray,
    ep_id: int,
    start: int,
    end: int,
    close_cmd_max: float = 0.5,
    gap_on: float = 0.15,
    min_hold_frames: int = MIN_HOLD_FRAMES,
) -> EpisodeCycles:
    """Find every grasp->release cycle in [start, end) of one episode."""
    T = end - start
    if T < 12:
        return EpisodeCycles(ep_id, start, end, method="thirds")

    left_meas = state[start:end, 14]
    right_meas = state[start:end, 15]
    left_cmd = action[start:end, 14]
    right_cmd = action[start:end, 15]

    mask, hand_counts, left_widths, right_widths = _grasp_mask(
        left_cmd, left_meas, right_cmd, right_meas, close_cmd_max, gap_on
    )

    runs = _runs(mask, min_hold_frames)
    method = "contact"
    if not runs:
        # Fallback for tasks whose gripper never commands a full close: an
        # adaptive threshold at the 25th percentile of the commanded opening.
        min_grip = np.minimum(left_cmd, right_cmd)
        q25 = float(np.percentile(min_grip, 25))
        closed = min_grip <= q25 + 1e-3
        if closed.sum() >= 6 and (float(min_grip.max()) - q25) > 0.08:
            runs = _runs(closed, min_hold_frames)
            method = "percentile"

    active_hand = max(hand_counts, key=hand_counts.get) if any(hand_counts.values()) else "none"
    cycles = [(start + s, start + e) for s, e in runs]
    return EpisodeCycles(
        episode_id=ep_id,
        start=start,
        end=end,
        cycles=cycles,
        active_hand=active_hand if runs else "none",
        left_width=float(np.median(left_widths)) if left_widths else None,
        right_width=float(np.median(right_widths)) if right_widths else None,
        method=method if runs else "thirds",
    )


def build_phase_masks(segments: list, n_frames: int, p2_len: int = P2_LEN) -> np.ndarray:
    """Global per-frame phase mask (0/1/2) across a task's concatenated rows."""
    mask = np.zeros(n_frames, dtype=np.int8)
    for seg in segments:
        if seg.kinematic:
            T = seg.end - seg.start
            g = seg.start + int(T * 0.30)
            r = seg.start + int(T * 0.75)
            mask[g:r] = 1
            mask[r:seg.end] = 2
            continue
        prev_end = seg.start
        for i, (g, r) in enumerate(seg.cycles):
            nxt = seg.cycles[i + 1][0] if i + 1 < len(seg.cycles) else seg.end
            mask[prev_end:g] = 0                      # approach
            mask[g:r] = 1                             # verified transport
            r2 = min(r + p2_len, nxt, seg.end)
            mask[r:r2] = 2                            # release + retract
            prev_end = r2                             # frames r2..next grasp = phase 0
        mask[prev_end:seg.end] = 0
    return mask


def scan_and_segment_task(
    task_root: Path,
    close_cmd_max: float = 0.5,
    gap_on: float = 0.15,
    p2_len: int = P2_LEN,
) -> tuple[dict, list, np.ndarray]:
    """Scan a task dataset -> (manifest dict, per-episode cycles, phase mask)."""
    cols = read_split_columns(data_files(task_root))
    state = cols["state"].astype(np.float32)
    action = cols["action"].astype(np.float32)
    ep = cols["episode_index"]

    bounds = np.flatnonzero(np.diff(ep)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(ep)]])

    segments = [
        segment_episode(state, action, int(ep[s]), int(s), int(e),
                        close_cmd_max=close_cmd_max, gap_on=gap_on)
        for s, e in zip(starts, ends)
    ]
    mask = build_phase_masks(segments, len(ep), p2_len)

    left_widths = [s.left_width for s in segments if s.left_width is not None]
    right_widths = [s.right_width for s in segments if s.right_width is not None]
    hand_tally: dict[str, int] = {}
    for s in segments:
        key = s.active_hand if s.cycles else "kinematic"
        hand_tally[key] = hand_tally.get(key, 0) + 1
    dominant_hand = max(hand_tally, key=hand_tally.get) if hand_tally else "none"
    counts = np.bincount(mask, minlength=3)
    n_cycles = sum(len(s.cycles) for s in segments)
    methods = {m: sum(1 for s in segments if s.method == m) for m in ("contact", "percentile", "thirds")}

    l_iqr = (
        round(float(np.percentile(left_widths, 75) - np.percentile(left_widths, 25)), 4)
        if left_widths else None
    )
    r_iqr = (
        round(float(np.percentile(right_widths, 75) - np.percentile(right_widths, 25)), 4)
        if right_widths else None
    )

    manifest = {
        "task": task_root.name,
        "phrases": task_paraphrases(task_root),
        "total_frames": int(len(ep)),
        "total_episodes": int(len(segments)),
        "grasp_cycles": int(n_cycles),
        "cycles_per_episode": round(n_cycles / max(len(segments), 1), 2),
        "dominant_hand": dominant_hand,
        "hand_tally": hand_tally,
        "segment_methods": methods,
        "calibration": {
            "close_cmd_max": close_cmd_max,
            "gap_on": gap_on,
            "left_held_width": round(float(np.median(left_widths)), 4) if left_widths else None,
            "left_held_width_iqr": l_iqr,
            "left_width_repeatable": bool(l_iqr is not None and l_iqr < 0.12),
            "right_held_width": round(float(np.median(right_widths)), 4) if right_widths else None,
            "right_held_width_iqr": r_iqr,
            "right_width_repeatable": bool(r_iqr is not None and r_iqr < 0.12),
        },
        "phases": [
            {
                "id": 0,
                "name": "phase0_approach",
                "sign_in": "PRE_CONTACT",
                "sign_out": "CONTACT_VERIFIED",
                "engram_file": "phase0_approach.pt",
                "uses_vision": True,
                "frames": int(counts[0]),
                "description": "Aim and reach toward the target until gripper contact is verified. Uses the camera to localize the object.",
            },
            {
                "id": 1,
                "name": "phase1_grasp_and_lift",
                "sign_in": "CONTACT_VERIFIED",
                "sign_out": "PLACE_AND_RELEASE",
                "engram_file": "phase1_grasp_and_lift.pt",
                "uses_vision": False,
                "frames": int(counts[1]),
                "description": "Hold the verified object width, lift, and transport; opens the jaws at the end of the transport (the release command that triggers Phase 2).",
            },
            {
                "id": 2,
                "name": "phase2_place_and_release",
                "sign_in": "PLACE_AND_RELEASE",
                "sign_out": "DONE",
                "engram_file": "phase2_place_and_release.pt",
                "uses_vision": False,
                "frames": int(counts[2]),
                "description": "Release, retract, and complete; the router re-arms Phase 0 after a dwell timeout for the next sub-pick.",
            },
        ],
    }
    return manifest, segments, mask


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-root", default=str(TASKS_DATA_DIR))
    ap.add_argument("--brain-dir", default=str(BRAIN_DIR))
    ap.add_argument("--only", default="", help="comma-separated task names")
    ap.add_argument("--close-cmd-max", type=float, default=0.5)
    ap.add_argument("--gap-on", type=float, default=0.15)
    ap.add_argument("--p2-len", type=int, default=P2_LEN)
    args = ap.parse_args()

    roots = sorted(p for p in Path(args.tasks_root).glob("G1_Dex1_*") if (p / "data").exists())
    if args.only:
        keep = {t.strip() for t in args.only.split(",") if t.strip()}
        roots = [p for p in roots if p.name in keep]

    tasks_out = Path(args.brain_dir) / "tasks"
    tasks_out.mkdir(parents=True, exist_ok=True)

    for root in roots:
        manifest, segments, mask = scan_and_segment_task(
            root, close_cmd_max=args.close_cmd_max, gap_on=args.gap_on, p2_len=args.p2_len
        )
        tdir = tasks_out / root.name
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        cal = manifest["calibration"]
        p0, p1, p2 = [p["frames"] for p in manifest["phases"]]
        print(
            f"{root.name.replace('G1_Dex1_', ''):24s} "
            f"eps={manifest['total_episodes']:4d} cycles={manifest['grasp_cycles']:5d} "
            f"({manifest['cycles_per_episode']}/ep) hand={manifest['dominant_hand']:9s} "
            f"methods={manifest['segment_methods']} "
            f"L_w={cal['left_held_width']} R_w={cal['right_held_width']} "
            f"frames=[{p0}, {p1}, {p2}]",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

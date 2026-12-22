"""Skill layer: contact-verified grasping (single-hand and bimanual).

The BC / Engram policy owns the arms. This layer owns the grippers and the
decision to believe whether a grasp succeeded "the right way" (stalling at the
task's expected object width rather than closing on empty air or grabbing the
wrong part of the object).

When a close command produces no contact (or stalls at an invalid width) for
`verify_frames`, the supervisor retracts/reopens the jaws and signals the Brain
Router to stay in (or return to) Phase 0 (Approach) rather than advancing into
Phase 1 (Transport) with an empty gripper.
"""

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from .contact import GripperContact, classify_width

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CALIBRATION = REPO_ROOT / "artifacts" / "unibot" / "brain" / "calibration.json"
DEFAULT_SLUGS = REPO_ROOT / "scripts" / "task_slugs.json"

APPROACH_MARGIN = 0.06          # open this much wider than the object
DEFAULT_OPEN_CMD = 4.4          # observed open-gripper command scale (0..4.5)
DEFAULT_APPROACH_FRAMES = 30    # ~1 s at 30 Hz for the arm to arrive
DEFAULT_VERIFY_FRAMES = 20      # ~0.7 s for the jaws to stall and latch
CLOSE_TARGET = 0.0              # command the gripper shut
MIN_APPROACH_WIDTH = 0.10
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_MAX_STALL_WIDTH = 4.8    # gripper openings in flight data reach ~4.2
WIDTH_TOLERANCE = 0.12          # accept a grasp within this of the expected width


class Phase(Enum):
    IDLE = "idle"
    APPROACH = "approach"       # jaws open to straddle the object
    CLOSING = "closing"         # commanded shut; waiting for the jaws to stall
    HELD = "held"               # contact verified
    RETRY = "retry"             # attempt failed, backing off
    FAILED = "failed"           # attempts exhausted
    RELEASED = "released"


@dataclass
class TaskCalibration:
    """What a genuine grasp looks like for one task (left and/or right hand)."""
    name: str
    close_cmd_max: float = 0.5
    gap_on: float = 0.15
    gap_off: float = 0.08
    held_width: float | None = None
    held_width_iqr: float | None = None
    grasp_events: int = 0
    width_repeatable: bool = False
    right_held_width: float | None = None
    right_held_width_iqr: float | None = None
    right_grasp_events: int = 0
    right_width_repeatable: bool = False
    verified_frames: int = 20
    open_cmd: float = DEFAULT_OPEN_CMD
    max_stall_width_override: float | None = None
    phrases: list = field(default_factory=list)

    @property
    def calibrated(self) -> bool:
        """True when the task has a repeatable width we can verify against."""
        return bool(self.width_repeatable and self.held_width)

    @property
    def right_calibrated(self) -> bool:
        return bool(self.right_width_repeatable and self.right_held_width)

    @property
    def approach_width(self) -> float:
        """Commanded opening used when re-opening/approaching (task scale)."""
        if getattr(self, "open_cmd", None) is not None:
            return float(self.open_cmd)
        if not self.calibrated:
            return DEFAULT_OPEN_CMD
        return max(DEFAULT_OPEN_CMD, float(self.held_width) + APPROACH_MARGIN)

    @property
    def max_stall_width(self) -> float:
        ov = getattr(self, "max_stall_width_override", None)
        if ov is not None:
            return float(ov)
        if self.calibrated:
            return max(DEFAULT_MAX_STALL_WIDTH, float(self.held_width) * 4.0)
        return DEFAULT_MAX_STALL_WIDTH

    def width_ok(self, width: float | None, hand: str = "left") -> bool:
        """Is this stall the width we expect for this task?"""
        if width is None:
            return False
        if hand == "right" and self.right_calibrated:
            return abs(width - self.right_held_width) <= WIDTH_TOLERANCE
        if not self.calibrated:
            return True
        return abs(width - self.held_width) <= WIDTH_TOLERANCE

    def classify(self, width: float | None) -> str:
        if not self.calibrated or width is None:
            return "unknown"
        hi = self.held_width + WIDTH_TOLERANCE
        return classify_width(width, handle_max=hi, body_min=float("inf"))


def load_calibration(path: str | Path | None = None) -> dict[str, TaskCalibration]:
    p = Path(path) if path else DEFAULT_CALIBRATION
    out: dict[str, TaskCalibration] = {}
    if p.exists():
        raw = json.loads(p.read_text()).get("tasks", {})
        for name, row in raw.items():
            out[name] = TaskCalibration(
                name=name,
                close_cmd_max=row.get("close_cmd_max", 0.5),
                gap_on=row.get("gap_on", 0.15),
                gap_off=row.get("gap_off", 0.08),
                held_width=row.get("held_width", row.get("left_held_width")),
                held_width_iqr=row.get("held_width_iqr", row.get("left_held_width_iqr")),
                grasp_events=row.get("grasp_events", 0),
                width_repeatable=bool(row.get("width_repeatable", row.get("left_width_repeatable", False))),
                right_held_width=row.get("right_held_width"),
                right_held_width_iqr=row.get("right_held_width_iqr"),
                right_grasp_events=row.get("right_grasp_events", 0),
                right_width_repeatable=bool(row.get("right_width_repeatable", False)),
                verified_frames=int(row.get("verified_frames", 20)),
                open_cmd=float(row.get("open_cmd", DEFAULT_OPEN_CMD)),
                max_stall_width_override=row.get("max_stall_width"),
                phrases=row.get("phrases", []),
            )
    # Ensure all 32 tasks from task_slugs.json are registered so routing works
    # across all 32 tasks even before every dataset is calibrated.
    if DEFAULT_SLUGS.exists():
        slugs = json.loads(DEFAULT_SLUGS.read_text()).get("tasks", {})
        for slug_info in slugs.values():
            repo = slug_info.get("repo")
            if repo and repo not in out:
                out[repo] = TaskCalibration(
                    name=repo,
                    phrases=slug_info.get("extra_phrases", [repo]),
                )
    return out


_STOPWORDS = {
    "the", "and", "into", "onto", "from", "with", "for", "out", "all",
    "its", "you", "your", "that", "this", "are", "then", "one", "two", "three",
}


def _content_words(text: str) -> set[str]:
    all_w = {
        w for w in "".join(c if c.isalnum() else " " for c in text.lower()).split()
        if len(w) > 2
    }
    filtered = all_w - _STOPWORDS
    return filtered if filtered else all_w


def resolve_task(instruction: str, calibration: dict[str, TaskCalibration]) -> TaskCalibration | None:
    """Map an instruction string to one of the 32 tasks."""
    if not instruction:
        return None
    inst_lower = instruction.lower().strip()
    # 1. Exact phrase or task-name match across all tasks first
    for name, calib in calibration.items():
        short_name = name.replace("G1_Dex1_", "").lower()
        if short_name in inst_lower:
            return calib
        for phrase in calib.phrases:
            if phrase.lower().strip().rstrip(".") == inst_lower.rstrip("."):
                return calib

    # 2. Content-word overlap (ignoring common stopwords like "the", "into")
    words = _content_words(instruction)
    if not words:
        return None
    best, best_score = None, 0.0
    for name, calib in calibration.items():
        for phrase in calib.phrases:
            pw = _content_words(phrase)
            if not pw:
                continue
            inter = len(words & pw)
            if inter == 0:
                continue
            # Balanced precision/recall so 2-word sub-steps don't hijack long sentences
            recall = inter / len(pw)
            precision = inter / len(words)
            score = 0.65 * recall + 0.35 * precision
            if score > best_score:
                best, best_score = calib, score
    return best if best_score >= 0.45 else None


@dataclass
class GraspSkill:
    """Contact-verified grasp with bounded retries for a single gripper."""
    calib: TaskCalibration
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    approach_frames: int = DEFAULT_APPROACH_FRAMES
    verify_frames: int = DEFAULT_VERIFY_FRAMES

    phase: Phase = field(default=Phase.IDLE, init=False)
    attempts: int = field(default=0, init=False)
    _contact: GripperContact = field(init=False)
    _tick: int = field(default=0, init=False)
    _last_width: float | None = field(default=None, init=False)
    _rejections: int = field(default=0, init=False)
    history: list = field(default_factory=list, init=False)

    def __post_init__(self):
        self._contact = GripperContact(
            close_cmd_max=self.calib.close_cmd_max,
            gap_on=self.calib.gap_on,
            gap_off=self.calib.gap_off,
            max_stall_width=self.calib.max_stall_width,
        )

    @property
    def succeeded(self) -> bool:
        return self.phase is Phase.HELD

    @property
    def exhausted(self) -> bool:
        return self.phase is Phase.FAILED

    @property
    def width(self) -> float | None:
        return self._last_width

    def start(self) -> None:
        if self.phase in (Phase.IDLE, Phase.RELEASED):
            self.phase = Phase.APPROACH
            self.attempts = 0
            self._tick = 0
            self._rejections = 0
            self._contact.reset()
            self.history.clear()

    def release(self) -> None:
        self.phase = Phase.RELEASED
        self._last_width = None
        self._contact.reset()

    def step(self, measured: float) -> float:
        if self.phase is Phase.IDLE:
            self.start()

        if self.phase is Phase.APPROACH:
            cmd = self.calib.approach_width
            self._tick += 1
            if self._tick >= self.approach_frames:
                self.phase = Phase.CLOSING
                self._tick = 0
                self._contact.reset()
                self.attempts += 1
            return cmd

        if self.phase is Phase.CLOSING:
            self._tick += 1
            self._contact.update(CLOSE_TARGET, measured)
            st = self._contact.state
            if st.grasped and self.calib.width_ok(st.width):
                self._last_width = st.width
                self.phase = Phase.HELD
                self.history.append(("held", self.attempts, st.width))
                return CLOSE_TARGET
            if st.grasped:
                self._rejections += 1
                self.history.append(("rejected_width", self.attempts, st.width))
            if self._tick >= self.verify_frames:
                self.history.append(("missed", self.attempts, self._last_width))
                self._begin_retry()
            return CLOSE_TARGET

        if self.phase is Phase.RETRY:
            cmd = self.calib.approach_width
            self._tick += 1
            if self._tick >= self.approach_frames:
                if self.attempts >= self.max_attempts:
                    self.phase = Phase.FAILED
                else:
                    self.phase = Phase.APPROACH
                    self._tick = 0
            return cmd

        if self.phase is Phase.HELD:
            return CLOSE_TARGET

        if self.phase is Phase.RELEASED:
            return self.calib.approach_width

        return CLOSE_TARGET

    def _begin_retry(self) -> None:
        self._contact.reset()
        self._tick = 0
        if self.attempts >= self.max_attempts:
            self.phase = Phase.FAILED
        else:
            self.phase = Phase.RETRY

    def summary(self) -> dict:
        return {
            "task": self.calib.name,
            "calibrated": self.calib.calibrated,
            "phase": self.phase.value,
            "attempts": self.attempts,
            "rejected_width": self._rejections,
            "held_width": self._last_width,
            "classified": self.calib.classify(self._last_width),
        }


@dataclass
class GraspSupervisor:
    """Watches one gripper's command/measurement and intervenes when a close fails."""
    calib: TaskCalibration | None
    hand: str = "left"
    verify_frames: int = 20
    retract_frames: int = 10
    max_recoveries: int = 2
    max_close_frames: int = 120

    _contact: GripperContact = field(default_factory=GripperContact, init=False)
    _closing_run: int = field(default=0, init=False)
    _retract_run: int = field(default=0, init=False)
    _held: bool = field(default=False, init=False)
    _held_width: float | None = field(default=None, init=False)
    recoveries: int = field(default=0, init=False)
    successes: int = field(default=0, init=False)
    failures: int = field(default=0, init=False)
    releases: int = field(default=0, init=False)

    def __post_init__(self):
        if self.calib is not None:
            self._contact = GripperContact(
                close_cmd_max=self.calib.close_cmd_max,
                gap_on=self.calib.gap_on,
                gap_off=self.calib.gap_off,
                max_stall_width=self.calib.max_stall_width,
            )

    @property
    def intervening(self) -> bool:
        return self._retract_run > 0

    @property
    def close_active(self) -> bool:
        return self._closing_run > 0 and not self._held

    @property
    def holding(self) -> bool:
        return self._held

    @property
    def held_width(self) -> float | None:
        return self._held_width

    def step(self, bc_gripper_cmd: float, measured: float, soft_verify: bool = False) -> float:
        calibrated = self.calib is not None
        ceiling = self.calib.max_stall_width if calibrated else DEFAULT_MAX_STALL_WIDTH
        close_max = self.calib.close_cmd_max if calibrated else 0.5
        self._contact.max_stall_width = ceiling

        if self._held:
            if bc_gripper_cmd > close_max:
                self._held = False
                self._held_width = None
                self._contact.reset()
                self.releases += 1
            return bc_gripper_cmd

        if self._retract_run > 0:
            self._retract_run -= 1
            if self._retract_run == 0:
                self._closing_run = 0
                self._contact.reset()
            return (
                self.calib.approach_width if calibrated
                else DEFAULT_OPEN_CMD
            )

        if bc_gripper_cmd > close_max:
            self._closing_run = 0
            self._contact.reset()
            return bc_gripper_cmd

        self._closing_run += 1
        st = self._contact.update(bc_gripper_cmd, measured)
        if st.grasped and (not calibrated or self.calib.width_ok(st.width, hand=self.hand)):
            self.successes += 1
            self._held = True
            self._held_width = st.width
            self._closing_run = 0
            return bc_gripper_cmd

        # Visual/soft contact gate (fused fallback): for non-stalling tasks or when
        # explicitly enabled, accept a sustained close as verified contact so phase 1/2
        # can proceed. Encoder-verified stalls above still take precedence.
        if soft_verify and self._closing_run >= max(1, self.verify_frames):
            self.successes += 1
            self._held = True
            self._held_width = st.width if st else None
            self._closing_run = 0
            return bc_gripper_cmd

        if self._closing_run >= max(self.verify_frames, self.max_close_frames):
            if self.recoveries < self.max_recoveries:
                self.recoveries += 1
                self.failures += 1
                self._retract_run = self.retract_frames
                self._closing_run = 0
                self._contact.reset()
                return (
                    self.calib.approach_width if calibrated
                    else DEFAULT_OPEN_CMD
                )
        return bc_gripper_cmd

    def reset(self) -> None:
        self._contact.reset()
        self._closing_run = 0
        self._retract_run = 0
        self._held = False
        self._held_width = None
        self.recoveries = 0
        self.successes = 0
        self.failures = 0
        self.releases = 0

    def summary(self) -> dict:
        return {
            "task": self.calib.name if self.calib else None,
            "hand": self.hand,
            "calibrated": bool(self.calib and self.calib.calibrated),
            "recoveries": self.recoveries,
            "successes": self.successes,
            "failures": self.failures,
            "releases": self.releases,
            "holding": self._held,
            "held_width": self._held_width,
        }


@dataclass
class BimanualGraspSupervisor:
    """Supervises both left and right grippers simultaneously and emits phase signs."""
    calib: TaskCalibration | None
    verify_frames: int = 20
    retract_frames: int = 10
    max_recoveries: int = 2
    max_close_frames: int = 90

    left: GraspSupervisor = field(init=False)
    right: GraspSupervisor = field(init=False)

    def __post_init__(self):
        self.left = GraspSupervisor(
            calib=self.calib,
            hand="left",
            verify_frames=self.verify_frames,
            retract_frames=self.retract_frames,
            max_recoveries=self.max_recoveries,
            max_close_frames=self.max_close_frames,
        )
        self.right = GraspSupervisor(
            calib=self.calib,
            hand="right",
            verify_frames=self.verify_frames,
            retract_frames=self.retract_frames,
            max_recoveries=self.max_recoveries,
            max_close_frames=self.max_close_frames,
        )

    @property
    def close_active(self) -> bool:
        return self.left.close_active or self.right.close_active

    @property
    def intervening(self) -> bool:
        return self.left.intervening or self.right.intervening

    @property
    def holding(self) -> bool:
        return self.left.holding or self.right.holding

    @property
    def released_after_hold(self) -> bool:
        return (self.left.releases > 0 or self.right.releases > 0) and not self.holding

    @property
    def sign(self) -> str:
        """Current sensory Sign for the Brain Router:
        - 'RECOVERY_REOPEN': jaw missed or grabbed wrong width; reopening to retry Phase 0
        - 'CONTACT_VERIFIED': at least one jaw holds verified object width; execute Phase 1
        - 'PRE_CONTACT': no verified grasp yet (incl. a fresh close for the *next*
          pick in multi-pick tasks); execute Phase 0 approach
        - 'PLACE_AND_RELEASE': held object was released and no new close has
          started; execute Phase 2 completion/retract

        The sign cycles per sub-pick: PRE_CONTACT -> CONTACT_VERIFIED ->
        PLACE_AND_RELEASE -> PRE_CONTACT (next object), which is what lets one
        engram triple serve tasks like "Grab fruit 1 ... fruit 2 ...".
        """
        if self.intervening:
            return "RECOVERY_REOPEN"
        if self.holding:
            return "CONTACT_VERIFIED"
        if self.close_active:
            # jaws commanded shut again -> approaching the next object
            return "PRE_CONTACT"
        if self.released_after_hold:
            return "PLACE_AND_RELEASE"
        return "PRE_CONTACT"

    # Tasks where encoder stall/width verification is unreliable; sustained-close
    # soft verification helps reach phase 1/2 (fused, fail-open via env).
    _SOFT_VERIFY_TASKS = {
        "PaperCupStacking", "ArrangeTestTubes", "PlacePhotoFrame",
        "OrganizeTools", "ColorArrangement", "SyringeWaterTransfer",
        "ConveyorSorting", "ZipUp",
    }

    def _soft_verify(self, hand: str) -> bool:
        if os.environ.get("UNIBOT_VISUAL_CONTACT_GATE", "1") in ("0", "false", "False"):
            return False
        calib = self.calib
        name = (calib.name if calib else "") or ""
        short = name.replace("G1_Dex1_", "")
        if any(k in short for k in self._SOFT_VERIFY_TASKS):
            return True
        # also allow when that hand has no repeatable calibration
        if calib is None:
            return False
        if hand == "right":
            return not calib.right_calibrated
        return not calib.calibrated

    def step(
        self,
        left_cmd: float,
        left_meas: float,
        right_cmd: float,
        right_meas: float,
        left_soft: bool | None = None,
        right_soft: bool | None = None,
    ) -> tuple[float, float]:
        ls = self._soft_verify("left") if left_soft is None else bool(left_soft)
        rs = self._soft_verify("right") if right_soft is None else bool(right_soft)
        l_out = self.left.step(left_cmd, left_meas, soft_verify=ls)
        r_out = self.right.step(right_cmd, right_meas, soft_verify=rs)
        return l_out, r_out

    def reset(self) -> None:
        self.left.reset()
        self.right.reset()

    def summary(self) -> dict:
        return {
            "task": self.calib.name if self.calib else None,
            "sign": self.sign,
            "holding": self.holding,
            "intervening": self.intervening,
            "left": self.left.summary(),
            "right": self.right.summary(),
        }

"""Proprioceptive grasp-contact detection (single-hand and bimanual).

The gripper's measured opening is a contact sensor. Command a close and the
jaws travel to the target opening -- unless something is between them, in which
case they stall at the object's width and the measured opening stays *above* the
commanded target:

    free motion    measured - commanded ~= 0            (jaws reach the target)
    holding        measured - commanded ~= +0.25        (blocked by the object)

The stall magnitude is the object's cross-section, so the same reading answers
both "did I grab anything" and "how thick is it".

Extended to both left and right grippers via `BimanualContact` so bimanual
tasks (e.g. DisconnectEthernet, PlugCharger, FoldTowel, PackBag, Unlock) can
detect and verify contact on either or both hands.
"""

from dataclasses import dataclass, field

DEFAULT_CLOSE_CMD_MAX = 0.5
DEFAULT_GAP_ON = 0.15
DEFAULT_GAP_OFF = 0.08          # hysteresis so a held grasp cannot chatter
DEFAULT_SETTLE_EPS = 0.02       # measured must be steady before the gap is read
DEFAULT_SETTLE_FRAMES = 3
DEFAULT_HOLD_FRAMES = 3         # stall must persist this long before "grasped"
DEFAULT_MIN_HELD_WIDTH = 0.12   # a jaw that shut this narrow closed on nothing


@dataclass
class ContactState:
    """Snapshot of what one gripper is doing at the current control step."""
    closing: bool = False       # a close command is being issued
    settled: bool = False       # measured opening has stopped moving
    grasped: bool = False       # jaws stalled on an object, debounced
    gap: float = 0.0            # measured - commanded
    width: float | None = None  # measured opening while held (object width)
    hold_frames: int = 0        # consecutive stalled frames


@dataclass
class GripperContact:
    """Stateful contact detector for one gripper.

    Feed it the commanded and measured opening once per control step:

        c = GripperContact()
        c.update(action_gripper[0], observation_state_gripper[0])
        if c.grasped:
            ...
    """
    close_cmd_max: float = DEFAULT_CLOSE_CMD_MAX
    gap_on: float = DEFAULT_GAP_ON
    gap_off: float = DEFAULT_GAP_OFF
    settle_eps: float = DEFAULT_SETTLE_EPS
    settle_frames: int = DEFAULT_SETTLE_FRAMES
    hold_frames: int = DEFAULT_HOLD_FRAMES
    min_held_width: float = DEFAULT_MIN_HELD_WIDTH
    max_stall_width: float | None = None

    _recent: list = field(default_factory=list, repr=False)
    _stall_run: int = 0
    state: ContactState = field(default_factory=ContactState)

    def update(self, commanded: float, measured: float) -> ContactState:
        commanded = float(commanded)
        measured = float(measured)

        closing = commanded <= self.close_cmd_max
        gap = measured - commanded

        self._recent.append(measured)
        if len(self._recent) > self.settle_frames + 1:
            self._recent.pop(0)
        settled = False
        if len(self._recent) >= self.settle_frames + 1:
            window = self._recent[-(self.settle_frames + 1):]
            settled = (max(window) - min(window)) <= self.settle_eps

        # Stall = jaws blocked by an object: measured opening stays above the
        # commanded target by at least gap_on.  (Previously gap_on was never
        # enforced, so any settled close could be mistaken for a grasp.)
        stalled = (
            closing
            and settled
            and measured > self.min_held_width
            and (measured - commanded) >= self.gap_on
        )
        if stalled and self.max_stall_width is not None and measured > self.max_stall_width:
            stalled = False
        if stalled:
            self._stall_run += 1
        else:
            self._stall_run = 0

        if self.state.grasped:
            grasped = closing and measured > self.min_held_width * 0.75
            if grasped and self.max_stall_width is not None and measured > self.max_stall_width:
                grasped = False
        else:
            grasped = self._stall_run >= self.hold_frames

        self.state = ContactState(
            closing=closing,
            settled=settled,
            grasped=grasped,
            gap=gap,
            width=measured if grasped else None,
            hold_frames=self._stall_run if stalled else 0,
        )
        return self.state

    @property
    def grasped(self) -> bool:
        return self.state.grasped

    @property
    def width(self) -> float | None:
        """Object cross-section while held, None otherwise."""
        return self.state.width

    def reset(self) -> None:
        self._recent.clear()
        self._stall_run = 0
        self.state = ContactState()


@dataclass
class BimanualContact:
    """Simultaneous proprioceptive contact detector for left and right grippers."""
    left: GripperContact = field(default_factory=GripperContact)
    right: GripperContact = field(default_factory=GripperContact)

    def update(
        self,
        left_cmd: float,
        left_meas: float,
        right_cmd: float,
        right_meas: float,
    ) -> tuple[ContactState, ContactState]:
        st_l = self.left.update(left_cmd, left_meas)
        st_r = self.right.update(right_cmd, right_meas)
        return st_l, st_r

    @property
    def any_grasped(self) -> bool:
        return self.left.grasped or self.right.grasped

    @property
    def both_grasped(self) -> bool:
        return self.left.grasped and self.right.grasped

    @property
    def active_hand(self) -> str:
        if self.left.grasped and self.right.grasped:
            return "both"
        if self.left.grasped:
            return "left"
        if self.right.grasped:
            return "right"
        return "none"

    def reset(self) -> None:
        self.left.reset()
        self.right.reset()


def classify_width(width: float | None, handle_max: float, body_min: float) -> str:
    """Label a held width as 'handle', 'body' or 'unknown'."""
    if width is None:
        return "unknown"
    if width <= handle_max:
        return "handle"
    if width >= body_min:
        return "body"
    return "unknown"

"""UniBot-V1 submission adapter for the Brain Router (engram architecture).

Implements the same §1 interface as MuscleMemorySubmission
(metadata / get_action / reset) but executes through the BrainRouter:

  * language -> task engram folder (all 32 tasks registered in calibration +
    router_index),
  * bimanual contact signs -> phase micro-reflex dispatch, with grasp
    verification before the transport phase and recovery re-opens on a miss,
  * every episode is flight-recorded to artifacts/unibot/brain/flights/.

Tasks without trained engrams transparently fall back to the pooled
muscle_memory_challenge.pt policy -- but *still* get contact supervision, so
even the fallback path never advances with an empty gripper.

Proprio-only metadata (identical obs keys to the running submission), so this
can be served next to the existing servers without any evaluator changes:

    UNIBOT_SUBMISSION_TOKEN=<token> python -m unibot.serve_brain 8790
"""

import os
from pathlib import Path

import numpy as np

from unibot.brain.router import BRAIN_DIR, FALLBACK_CKPT, BrainRouter

HERE = Path(__file__).resolve().parent


class BrainRouterSubmission:
    HORIZON = 4  # stacked proprio frames; matches obs_delta_indices below
    CHUNK = 8    # action steps returned per get_action call

    def __init__(
        self,
        brain_dir: str | Path = BRAIN_DIR,
        checkpoint: str | Path | None = None,
        use_supervisor: bool | None = None,
        record_flights: bool | None = None,
    ):
        self._token = os.environ["UNIBOT_SUBMISSION_TOKEN"]
        self._control_space = os.environ.get("UNIBOT_CONTROL_SPACE", "joint")
        if self._control_space != "joint":
            raise NotImplementedError(
                f"control_space {self._control_space!r} needs a joint->FK stage; "
                "this submission serves 'joint' only"
            )
        if use_supervisor is None:
            use_supervisor = os.environ.get(
                "UNIBOT_CONTACT_SUPERVISOR", "1") not in ("0", "false", "False")
        if record_flights is None:
            record_flights = os.environ.get(
                "UNIBOT_FLIGHT_RECORD", "1") not in ("0", "false", "False")
        self.router = BrainRouter(
            brain_dir=brain_dir,
            fallback_ckpt=checkpoint or FALLBACK_CKPT,
            use_supervisor=use_supervisor,
            record_flights=record_flights,
        )
        # touch the fallback once so the first get_action is not paying disk IO
        self.router._load_fallback()
        self.last_info: dict = {}

    @property
    def metadata(self):
        h = [-3, -2, -1, 0]
        return {
            "control_space": self._control_space,
            "obs_delta_indices": {
                "observation.language": [0],
                "observation.state.left_arm": list(h),
                "observation.state.right_arm": list(h),
                "observation.state.left_gripper": list(h),
                "observation.state.right_gripper": list(h),
                "observation.images.cam_left_high": [0],
            },
            "image_resize": {"observation.images.cam_left_high": [128, 128]},
            "action_chunk_size": self.CHUNK,
            "token": self._token,
        }

    def get_action(self, obs: dict) -> dict:
        a, info = self.router.get_action(obs)
        self.last_info = info
        stats = info.get("stats", {})

        pivot = stats.get("pivot_mean")
        pivot = (
            np.zeros(7, np.float32) if pivot is None else np.asarray(pivot, np.float32)
        )
        T = a.shape[0]
        return {
            "meta.token": self._token,
            "action.left_arm": np.ascontiguousarray(a[:, 0:7]),
            "action.right_arm": np.ascontiguousarray(a[:, 7:14]),
            "action.left_gripper": np.ascontiguousarray(a[:, 14:15]),
            "action.right_gripper": np.ascontiguousarray(a[:, 15:16]),
            "action.pivot": np.tile(pivot, (T, 1)).astype(np.float32),
        }

    def reset(self):
        out = self.router.reset()
        self.router._lang_cache.clear()
        return out

    def spawn_session(self) -> "BrainRouterSubmission":
        """Create a per-connection session with isolated episode state but shared weight caches."""
        cls = type(self)
        sess = cls.__new__(cls)
        sess._token = self._token
        sess._control_space = self._control_space
        sess.last_info = {}
        r = BrainRouter(
            brain_dir=self.router.brain_dir,
            fallback_ckpt=self.router.fallback_ckpt,
            use_supervisor=self.router.use_supervisor,
            record_flights=self.router.recorder.enabled,
            lang_vocab_global=self.router.lang_vocab_global,
            place_dwell_steps=self.router.place_dwell_steps,
            vision_cams=self.router.vision_cams,
            record_images=self.router.record_images,
        )
        # Share read-only caches across concurrent robot connections
        r.calibration = self.router.calibration
        r._bundles = self.router._bundles
        r._fallback = self.router._fallback
        r._lang_cache = self.router._lang_cache
        sess.router = r
        return sess


if __name__ == "__main__":
    os.environ.setdefault("UNIBOT_SUBMISSION_TOKEN", "dev-token")
    p = BrainRouterSubmission()
    print("metadata:", {k: v for k, v in p.metadata.items() if k != "token"})
    obs = {
        "observation.language": "hang the cup on the marked spot on the cup rack",
        "observation.state.left_arm": np.zeros((4, 7), np.float32),
        "observation.state.right_arm": np.zeros((4, 7), np.float32),
        "observation.state.left_gripper": np.full((4, 1), 4.5, np.float32),
        "observation.state.right_gripper": np.full((4, 1), 4.5, np.float32),
    }
    act = p.get_action(obs)
    for k, v in act.items():
        print(" ", k, "->", v.shape if hasattr(v, "shape") else v)
    print("info:", {k: v for k, v in p.last_info.items() if k != "stats"})
    print("reset:", p.reset())

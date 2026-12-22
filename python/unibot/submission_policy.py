"""UniBot-V1 submission adapter for the Muscle Memory policy.

Implements the §1 interface from unitreerobotics/unibot_submission:
    metadata (property) / get_action(obs) / reset()

Proprio-only pilot: declares only the observation keys the model consumes
(language + 4 stacked frames of arms and grippers), keeps latency flat and
deterministic (the §6 credibility metric). Serve it with serve.py.
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from unibot.muscle_memory import MuscleMemoryPolicy, hash_tokens  # noqa: E402

DEFAULT_CKPT = HERE.parents[1] / "artifacts" / "unibot" / "muscle_memory_challenge.pt"


class MuscleMemorySubmission:
    HORIZON = 4  # stacked proprio frames; matches obs_delta_indices below
    CHUNK = 8    # action steps returned per get_action call

    def __init__(self, checkpoint: str | Path | None = None):
        self._token = os.environ["UNIBOT_SUBMISSION_TOKEN"]
        self._control_space = os.environ.get("UNIBOT_CONTROL_SPACE", "joint")
        ckpt = torch.load(checkpoint or DEFAULT_CKPT, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        assert cfg["action_chunk_size"] == self.CHUNK and cfg["proprio_horizon"] == self.HORIZON, \
            f"checkpoint config {cfg} incompatible with wrapper"
        self.stats = ckpt["stats"]
        self.model = MuscleMemoryPolicy(
            action_chunk_size=cfg["action_chunk_size"],
            proprio_horizon=cfg["proprio_horizon"],
            num_loops=cfg["num_loops"],
            embed_dim=cfg["embed_dim"],
            use_vision=False,
        )
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self._lang_cache: dict[str, np.ndarray] = {}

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
            },
            "image_resize": {},
            "action_chunk_size": self.CHUNK,
            "token": self._token,
        }

    def _language(self, text: str) -> torch.Tensor:
        ids = self._lang_cache.get(text)
        if ids is None:
            ids = np.array(hash_tokens(text, 4096, 12), dtype=np.int64)
            self._lang_cache[text] = ids
        return torch.from_numpy(ids)[None]

    def _proprio(self, obs: dict) -> torch.Tensor:
        def get(key):
            a = np.asarray(obs[key], dtype=np.float32)
            return a.reshape(-1, a.shape[-1])  # (frames, dim), tolerate (frames,dim)
        left = get("observation.state.left_arm")     # (4,7)
        right = get("observation.state.right_arm")   # (4,7)
        lg = get("observation.state.left_gripper")   # (4,1)
        rg = get("observation.state.right_gripper")  # (4,1)
        state = np.concatenate([left, right, lg, rg], axis=1)  # (4,16)
        norm = (state - self.stats["state_mean"][None]) / (self.stats["state_std"][None] + 1e-6)
        return torch.from_numpy(norm.astype(np.float32))[None]

    @torch.no_grad()
    def get_action(self, obs: dict) -> dict:
        chunk, confidence = self.model(self._language(obs["observation.language"]),
                                       self._proprio(obs))
        a = chunk[0].numpy()
        a = a * self.stats["action_std"][None] + self.stats["action_mean"][None]
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        T = self.CHUNK
        # action.pivot is the shared lower-body target. The demos are not
        # zero-mean (dims 4 and 6 sit near 0.15 / 0.74), so hold the pooled
        # dataset mean rather than a zero vector -- a constant, deterministic
        # target that matches the posture the policy was cloned from.
        pivot = self.stats.get("pivot_mean")
        pivot = np.zeros(7, np.float32) if pivot is None else np.asarray(pivot, np.float32)
        action = {
            "meta.token": self._token,
            "action.left_gripper": a[:, 14:15],
            "action.right_gripper": a[:, 15:16],
            "action.pivot": np.tile(pivot, (T, 1)).astype(np.float32),
        }
        if self._control_space == "joint":
            action["action.left_arm"] = np.ascontiguousarray(a[:, 0:7])
            action["action.right_arm"] = np.ascontiguousarray(a[:, 7:14])
        else:
            raise NotImplementedError(
                "ee control space needs a joint->FK stage; submit with UNIBOT_CONTROL_SPACE=joint"
            )
        self._last_confidence = float(confidence)
        return action

    def reset(self):
        self._lang_cache.clear()
        return {"ok": True}


if __name__ == "__main__":
    os.environ.setdefault("UNIBOT_SUBMISSION_TOKEN", "dev-token")
    p = MuscleMemorySubmission()
    print("metadata:", {k: v for k, v in p.metadata.items() if k != "token"})
    obs = {
        "observation.language": "move the objects on the table",
        "observation.state.left_arm": np.zeros((4, 7), np.float32),
        "observation.state.right_arm": np.zeros((4, 7), np.float32),
        "observation.state.left_gripper": np.zeros((4, 1), np.float32),
        "observation.state.right_gripper": np.zeros((4, 1), np.float32),
    }
    act = p.get_action(obs)
    for k, v in act.items():
        print(" ", k, "->", v.shape if hasattr(v, "shape") else v)
    print("confidence:", getattr(p, "_last_confidence", None))

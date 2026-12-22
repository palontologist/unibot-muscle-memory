"""LeRobot v3.0 -> (language, proprio history) -> action chunk windows.

Reads the raw parquet the way the UniBot-V1 datasets ship (single
data/chunk-000/file-000.parquet plus meta/episodes + meta/tasks + stats.json).
No lerobot / pandas dependency; pyarrow is enough and keeps the eval image
thin.

Normalization: per-dim z-score from stats.json mean/std. Action targets are
absolute joint position commands (as recorded), so the policy is doing BC on
the demo distribution, not deltas — matches the "muscle memory" idea: recall
a trajectory fragment, don't plan one.
"""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from unibot.muscle_memory import hash_tokens, STATE_DIM


def load_episode_index(root: Path):
    """Return (dataset_from_index, dataset_to_index, task_string) per episode."""
    ep_files = sorted((root / "meta" / "episodes").glob("**/*.parquet"))
    froms, tos, tasks = [], [], []
    for f in ep_files:
        t = pq.read_table(f, columns=["dataset_from_index", "dataset_to_index", "tasks"])
        for row in t.to_pylist():
            froms.append(int(row["dataset_from_index"]))
            tos.append(int(row["dataset_to_index"]))
            tv = row["tasks"]
            # stored as a python list repr like "['move the objects on the table']"
            if isinstance(tv, str):
                tv = eval(tv)  # noqa: S307 — trusted local metadata
            tasks.append(tv[0] if tv else "")
    return list(zip(froms, tos, tasks))


def load_task_map(root: Path):
    """task_index -> instruction string."""
    t = pq.read_table(root / "meta" / "tasks.parquet")
    d = t.to_pydict()
    col = "__index_level_0__" if "__index_level_0__" in d else "task"
    return {int(i): s for i, s in zip(d["task_index"], d[col])}


def load_stats(root: Path):
    stats = json.load(open(root / "meta" / "stats.json"))
    return {
        "state_mean": np.array(stats["observation.state"]["mean"], dtype=np.float32),
        "state_std": np.array(stats["observation.state"]["std"], dtype=np.float32),
        "action_mean": np.array(stats["action"]["mean"], dtype=np.float32),
        "action_std": np.array(stats["action"]["std"], dtype=np.float32),
    }


class UnibotWindowDataset(Dataset):
    """Every valid frame t with: proprio = states[t-H+1 .. t], chunk = actions[t .. t+C-1].

    Windows never cross episode boundaries.
    """

    def __init__(self, root: str | Path, proprio_horizon: int = 4, chunk_size: int = 8,
                 stride: int = 1, lang_vocab: int = 4096, lang_max_tokens: int = 12):
        root = Path(root)
        self.proprio_horizon = proprio_horizon
        self.chunk_size = chunk_size
        self.lang_vocab = lang_vocab
        self.lang_max_tokens = lang_max_tokens
        self.stats = load_stats(root)

        df = pq.read_table(
            root / "data" / "chunk-000" / "file-000.parquet",
            columns=["observation.state", "action", "episode_index", "task_index"],
        ).to_pydict()
        states = np.stack([np.asarray(s, dtype=np.float32) for s in df["observation.state"]])
        actions = np.stack([np.asarray(a, dtype=np.float32) for a in df["action"]])
        ep_idx = np.asarray(df["episode_index"], dtype=np.int64)
        task_idx = np.asarray(df["task_index"], dtype=np.int64)

        task_map = load_task_map(root)

        self.lang_ids = np.zeros((len(states), lang_max_tokens), dtype=np.int64)
        for ti in np.unique(task_idx):
            ids = hash_tokens(task_map.get(int(ti), ""), lang_vocab, lang_max_tokens)
            self.lang_ids[task_idx == ti] = ids

        # build valid windows per episode (vectorized per episode)
        self.samples = []  # (row t, episode end)
        for ep in np.unique(ep_idx):
            rows = np.flatnonzero(ep_idx == ep)
            start, end = rows[0], rows[-1]
            for t in range(start + proprio_horizon - 1, end - chunk_size + 1, stride):
                self.samples.append((t, end))
        self.states = states
        self.actions = actions
        self.ep_idx = ep_idx

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        t, _end = self.samples[i]
        h = self.proprio_horizon
        prop = self.states[t - h + 1: t + 1]  # (h, 16)
        chunk = self.actions[t: t + self.chunk_size]  # (C, 16)
        s, ss = self.stats["state_mean"], self.stats["state_std"]
        a, as_ = self.stats["action_mean"], self.stats["action_std"]
        prop_n = (prop - s) / (ss + 1e-6)
        chunk_n = (chunk - a) / (as_ + 1e-6)
        return {
            "lang_ids": torch.from_numpy(self.lang_ids[t]),
            "proprio": torch.from_numpy(prop_n.astype(np.float32)),
            "chunk": torch.from_numpy(chunk_n.astype(np.float32)),
        }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2] / "data" / "unibot" / "diversemamanual_dual128"
    ds = UnibotWindowDataset(root, stride=200)
    print(f"{len(ds)} windows (stride 200) from {root.name}")
    b = ds[0]
    for k, v in b.items():
        print(f"  {k}: {tuple(v.shape)} {v.dtype}")
    print("  proprio[:2,:3] =", b["proprio"][:2, :3].tolist())
    print("  chunk[0,:3]    =", b["chunk"][0, :3].tolist())

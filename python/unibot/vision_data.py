"""Single-task vision dataset: cached frames paired with proprioception and actions.

The frame cache stores one image per `stride` source rows, so a sample is
anchored on a cached frame and the proprio history and action chunk are read
from the parquet at *source* row resolution:

    vision   = cached frame at row r
    proprio  = source rows r-3 .. r          (4 frames)
    action   = source rows r .. r+7          (8 frames, 267 ms at 30 fps)

Actions are therefore 8 consecutive source frames, not 8 cached frames -- the
chunk horizon must stay in source time or the policy learns to predict eight
times further ahead than it will be asked for.

Frames live in a uint8 memmap and are read per sample, never materialised: the
cache is larger than this box's free RAM.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from unibot.challenge_data import (aggregate_stats, data_files, read_split_columns,
                                   task_paraphrases)
from unibot.muscle_memory import hash_tokens, STATE_DIM

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "unibot" / "cache"


class VisionTaskDataset(Dataset):
    """Windowed BC samples with image + proprioception + language."""

    def __init__(self, task: str, camera: str = "head_stereo_left",
                 proprio_horizon: int = 4, chunk_size: int = 8,
                 lang_vocab: int = 4096, lang_max_tokens: int = 12,
                 max_samples: int = 0, seed: int = 0):
        self.task = task
        self.proprio_horizon = proprio_horizon
        self.chunk_size = chunk_size
        self.lang_vocab = lang_vocab
        self.lang_max_tokens = lang_max_tokens

        cache = CACHE / f"{task}_{camera}"
        meta = json.loads((cache / "meta.json").read_text())
        self.size = meta["size"]
        idx = np.load(cache / "index.npz")
        self.cache_rows = np.sort(idx["rows"])
        self.frames = np.memmap(cache / "frames.u8", dtype=np.uint8, mode="r",
                                shape=(meta["kept_frames"], self.size, self.size, 3))

        root = ROOT / "data" / "unibot" / "tasks" / task
        self.stats = aggregate_stats([root])
        cols = read_split_columns(data_files(root))
        self.state = cols["state"]
        self.action = cols["action"]
        ep = cols["episode_index"]

        bounds = np.flatnonzero(np.diff(ep)) + 1
        starts = np.concatenate([[0], bounds])
        ends = np.concatenate([bounds, [len(ep)]])

        anchors = []
        for s, e in zip(starts, ends):
            lo = s + proprio_horizon - 1
            hi = e - chunk_size
            if hi < lo:
                continue
            rows = np.arange(lo, hi + 1)
            j = np.searchsorted(self.cache_rows, rows)
            j = np.clip(j, 0, len(self.cache_rows) - 1)
            ok = (self.cache_rows[j] >= rows) & (self.cache_rows[j] - rows < max(int(idx["stride"]), 1) * 2)
            if ok.any():
                anchors.append(np.stack([rows[ok], j[ok]], axis=1))
        self.anchor = np.concatenate(anchors) if anchors else np.zeros((0, 2), np.int64)

        if max_samples and len(self.anchor) > max_samples:
            rng = np.random.default_rng(seed)
            keep = np.sort(rng.choice(len(self.anchor), max_samples, replace=False))
            self.anchor = self.anchor[keep]

        phrases = task_paraphrases(root) or [task]
        self._lang = [hash_tokens(p, lang_vocab, lang_max_tokens) for p in phrases]
        print(f"{task}/{camera}: {len(self.anchor)} samples from {len(starts)} episodes, "
              f"{len(phrases)} phrasings, frames {self.frames.shape}", flush=True)

    def __len__(self) -> int:
        return int(self.anchor.shape[0])

    def __getitem__(self, i):
        row, cidx = int(self.anchor[i, 0]), int(self.anchor[i, 1])
        h = self.proprio_horizon
        img = np.asarray(self.frames[cidx], dtype=np.float32) / 255.0     # (H,W,3)
        img = np.transpose(img, (2, 0, 1))[None]                          # (1,3,H,W)
        prop = self.state[row - h + 1:row + 1].astype(np.float32)
        chunk = self.action[row:row + self.chunk_size].astype(np.float32)

        s, ss = self.stats["state_mean"], self.stats["state_std"]
        a, as_ = self.stats["action_mean"], self.stats["action_std"]
        prop = (prop - s) / (ss + 1e-6)
        chunk = (chunk - a) / (as_ + 1e-6)

        pick = self._lang[np.random.randint(len(self._lang))]
        return {
            "lang_ids": torch.tensor(pick, dtype=torch.long),
            "proprio": torch.from_numpy(prop.astype(np.float32)),
            "chunk": torch.from_numpy(chunk.astype(np.float32)),
            "frames": torch.from_numpy(img),
        }


if __name__ == "__main__":
    ds = VisionTaskDataset("G1_Dex1_OrganizeBookshelf")
    b = ds[0]
    for k, v in b.items():
        print(f"  {k}: {tuple(v.shape)} {v.dtype}")
    print(f"  frames range [{b['frames'].min():.3f}, {b['frames'].max():.3f}]")
    assert b["proprio"].shape == (4, STATE_DIM) and b["chunk"].shape == (8, STATE_DIM)
    assert b["frames"].shape[0] == 1 and b["frames"].max() <= 1.0
    print("OK")
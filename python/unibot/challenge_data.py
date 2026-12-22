"""UniBot-V1 challenge task datasets -> (language, proprio) -> action chunk.

Two layouts are supported.

`ChallengeTaskDataset` is the one that matters for the submission. The 32
challenge task datasets (unitreerobotics/G1_Dex1_*) ship exactly the keys the
submission interface speaks:

    observation.state.left_arm / right_arm / left_gripper / right_gripper
    action.left_arm / right_arm / left_gripper / right_gripper / pivot

so a column maps 1:1 onto `get_action`'s return dict with no remapping. Each
dataset's `meta/tasks.parquet` holds five paraphrases of the instruction joined
by "@"; training samples one of them per epoch so the language conditioning is
not tied to a single phrasing (the evaluator supplies its own sentence).

Normalization is a single global z-score. Per-dataset stats.json cannot be used
here: at inference the policy is handed a sentence and must normalize without
being told which task it is, so the transform has to be task-independent. Global
mean/std are aggregated from each dataset's own stats.json weighted by its frame
count, using the law of total variance, which is exact for a pooled z-score.
"""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from unibot.muscle_memory import hash_tokens, STATE_DIM

STATE_KEYS = [
    "observation.state.left_arm",
    "observation.state.right_arm",
    "observation.state.left_gripper",
    "observation.state.right_gripper",
]
ACTION_KEYS = [
    "action.left_arm",
    "action.right_arm",
    "action.left_gripper",
    "action.right_gripper",
]


def data_files(root: Path) -> list[Path]:
    """All data parquets, in file order. A task dataset splits into several
    files (file-000.parquet, file-001.parquet, ...) inside one chunk dir."""
    return sorted((root / "data").glob("**/*.parquet"))


def _column_to_2d(col) -> np.ndarray:
    """(rows, width) from a parquet column, without building Python objects.

    `to_pylist`/`to_pydict` would materialise one list per row, which is
    hundreds of MB of overhead per chunk on a 3 GB-RAM box; a FixedSizeListArray's
    flat buffer can just be reshaped. The column's own dtype is preserved, so
    integer columns like episode_index stay integral.
    """
    import pyarrow as pa

    if pa.types.is_fixed_size_list(col.type):
        flat = col.combine_chunks().values.to_numpy(zero_copy_only=False)
        return flat.reshape(-1, col.type.list_size)
    return col.to_numpy(zero_copy_only=False).reshape(-1, 1)


def read_split_columns(paths: list[Path]) -> dict[str, np.ndarray]:
    """Concatenate the columns we need across a task's data files."""
    parts: dict[str, list[np.ndarray]] = {}
    for p in paths:
        pf = pq.ParquetFile(p)
        cols = [c for c in STATE_KEYS + ACTION_KEYS + ["episode_index"]
                if c in pf.schema_arrow.names]
        t = pf.read(columns=cols)
        for k in cols:
            parts.setdefault(k, []).append(_column_to_2d(t[k]))
    out = {}
    for k, v in parts.items():
        out[k] = np.concatenate(v) if len(v) > 1 else v[0]
    out["state"] = np.concatenate(
        [out[k] for k in STATE_KEYS], axis=1
    ).astype(np.float32).astype(np.float16)
    out["action"] = np.concatenate(
        [out[k] for k in ACTION_KEYS], axis=1
    ).astype(np.float32).astype(np.float16)
    out["episode_index"] = out["episode_index"].ravel()
    return out


_SLUG_INDEX = Path(__file__).resolve().parents[2] / "scripts" / "task_slugs.json"
_EXTRA_CACHE: dict[str, list[str]] | None = None


def extra_phrases(repo_name: str) -> list[str]:
    """Organizer-authored phrasings for a task, keyed by dataset repo name.

    tasks.parquet carries five paraphrases, but the evaluator writes its own
    instruction. The challenge site's task descriptions and scoring-step names
    are much closer to that wording, so they are mixed into training. Language
    is the only conditioning this proprio policy gets, so phrase coverage is
    the whole generalisation story here.
    """
    global _EXTRA_CACHE
    if _EXTRA_CACHE is None:
        try:
            tasks = json.loads(_SLUG_INDEX.read_text())["tasks"]
            _EXTRA_CACHE = {v["repo"]: v.get("extra_phrases", []) for v in tasks.values()
                            if v.get("repo")}
        except Exception:  # noqa: BLE001 — augmentation is best-effort
            _EXTRA_CACHE = {}
    return _EXTRA_CACHE.get(repo_name, [])


def task_paraphrases(root: Path) -> list[str]:
    """Instruction variants for one task dataset.

    Five phrasings from meta/tasks.parquet (split on the "@" joiner) plus the
    organizer's own descriptions for the task.
    """
    p = root / "meta" / "tasks.parquet"
    out: list[str] = []
    if p.exists():
        d = pq.read_table(p).to_pydict()
        col = "task" if "task" in d else next(c for c in d if c != "task_index")
        for s in d[col]:
            out.extend(v.strip() for v in str(s).split("@") if v.strip())
    out.extend(extra_phrases(root.name))
    seen, uniq = set(), []
    for v in out:
        if v not in seen:
            seen.add(v)
            uniq.append(v)
    return uniq or [root.name]


def aggregate_stats(roots: list[Path]) -> dict[str, np.ndarray]:
    """Pooled z-score over every task, via the law of total variance.

    Each dataset's stats.json reports mean/std over its own frames, so weighting
    by frame count reconstructs the exact global first and second moments.
    """
    n_tot = m_tot = m2_tot = 0.0
    am_tot = a2_tot = 0.0
    pv = np.zeros(7, dtype=np.float64)
    for root in roots:
        info = json.load(open(root / "meta" / "info.json"))
        n = float(info["total_frames"])
        st = json.load(open(root / "meta" / "stats.json"))

        s_mean = np.concatenate([
            np.asarray(st["observation.state.left_arm"]["mean"], np.float64),
            np.asarray(st["observation.state.right_arm"]["mean"], np.float64),
            np.asarray(st["observation.state.left_gripper"]["mean"], np.float64).reshape(1),
            np.asarray(st["observation.state.right_gripper"]["mean"], np.float64).reshape(1),
        ])
        s_std = np.concatenate([
            np.asarray(st["observation.state.left_arm"]["std"], np.float64),
            np.asarray(st["observation.state.right_arm"]["std"], np.float64),
            np.asarray(st["observation.state.left_gripper"]["std"], np.float64).reshape(1),
            np.asarray(st["observation.state.right_gripper"]["std"], np.float64).reshape(1),
        ])
        a_mean = np.concatenate([
            np.asarray(st["action.left_arm"]["mean"], np.float64),
            np.asarray(st["action.right_arm"]["mean"], np.float64),
            np.asarray(st["action.left_gripper"]["mean"], np.float64).reshape(1),
            np.asarray(st["action.right_gripper"]["mean"], np.float64).reshape(1),
        ])
        a_std = np.concatenate([
            np.asarray(st["action.left_arm"]["std"], np.float64),
            np.asarray(st["action.right_arm"]["std"], np.float64),
            np.asarray(st["action.left_gripper"]["std"], np.float64).reshape(1),
            np.asarray(st["action.right_gripper"]["std"], np.float64).reshape(1),
        ])

        n_tot += n
        m_tot += n * s_mean
        m2_tot += n * (s_std ** 2 + s_mean ** 2)
        am_tot += n * a_mean
        a2_tot += n * (a_std ** 2 + a_mean ** 2)
        # action.pivot is near-constant per task but not zero (dims 4 and 6 sit
        # around 0.15 / 0.74), so the neutral waist target is the dataset mean
        # rather than a zero vector.
        if "action.pivot" in st:
            pv += n * np.asarray(st["action.pivot"]["mean"], np.float64)

    s_mean = m_tot / n_tot
    a_mean = am_tot / n_tot
    return {
        "state_mean": s_mean.astype(np.float32),
        "state_std": np.sqrt(np.maximum(m2_tot / n_tot - s_mean ** 2, 1e-8)).astype(np.float32),
        "action_mean": a_mean.astype(np.float32),
        "action_std": np.sqrt(np.maximum(a2_tot / n_tot - a_mean ** 2, 1e-8)).astype(np.float32),
        "pivot_mean": (pv / n_tot).astype(np.float32),
        "frame_count": n_tot,
    }


class ChallengeTaskDataset(Dataset):
    """Windowed BC samples pooled over several challenge task datasets.

    A window is proprio frames [t-H+1 .. t] plus action chunk [t .. t+C-1];
    windows never cross an episode boundary and stay inside one task.
    """

    def __init__(self, roots: list[str | Path], proprio_horizon: int = 4,
                 chunk_size: int = 8, stride: int = 1, lang_vocab: int = 4096,
                 lang_max_tokens: int = 12):
        roots = [Path(r) for r in roots]
        self.proprio_horizon = proprio_horizon
        self.chunk_size = chunk_size
        self.lang_vocab = lang_vocab
        self.lang_max_tokens = lang_max_tokens
        self.roots = roots
        self.stats = aggregate_stats(roots)

        states, actions, anchors, anchor_tasks, anchor_eps = [], [], [], [], []
        self.paraphrases: list[list[str]] = []
        offset = 0
        ep_offset = 0

        for ti, root in enumerate(roots):
            self.paraphrases.append(task_paraphrases(root) or [root.name])
            cols = read_split_columns(data_files(root))
            st, ac, ep = cols["state"], cols["action"], cols["episode_index"]

            # Rows are episode-contiguous once the task's files are read in
            # file order, so contiguous runs bound each episode.
            bounds = np.flatnonzero(np.diff(ep)) + 1
            starts = np.concatenate([[0], bounds])
            ends = np.concatenate([bounds, [len(ep)]])

            n_anchor = 0
            for s, e in zip(starts, ends):
                lo = s + proprio_horizon - 1  # need H history frames
                hi = e - chunk_size          # need C future actions
                if hi < lo:
                    continue
                a = np.arange(lo, hi + 1, stride)
                anchors.append((a + offset).astype(np.int64))
                anchor_tasks.append(np.full(len(a), ti, np.int16))
                anchor_eps.append(np.full(len(a), int(ep[s]) + ep_offset, np.int32))
                n_anchor += len(a)
            states.append(st)
            actions.append(ac)
            offset += len(ep)
            ep_offset += int(ep.max()) + 1
            print(f"  {root.name}: {len(ep)} frames, {ep.max() + 1} episodes, "
                  f"{len(self.paraphrases[-1])} paraphrase(s), {n_anchor} anchors",
                  flush=True)

        self.state = np.concatenate(states)
        self.action = np.concatenate(actions)
        self.anchor = np.concatenate(anchors) if anchors else np.zeros(0, np.int64)
        self.anchor_task = np.concatenate(anchor_tasks) if anchor_tasks else np.zeros(0, np.int16)
        self.anchor_ep = np.concatenate(anchor_eps) if anchor_eps else np.zeros(0, np.int32)
        self.task_ids = np.arange(len(roots), dtype=np.int16)
        del states, actions, anchors, anchor_tasks, anchor_eps

        # cache the hashed language ids per (task, paraphrase)
        self._lang_cache = [
            [hash_tokens(v, lang_vocab, lang_max_tokens) for v in variants]
            for variants in self.paraphrases
        ]

    def __len__(self) -> int:
        return int(self.anchor.shape[0])

    def __getitem__(self, i):
        t = int(self.anchor[i])
        ti = int(self.anchor_task[i])
        h = self.proprio_horizon
        prop = self.state[t - h + 1:t + 1].astype(np.float32)   # (H, 16)
        chunk = self.action[t:t + self.chunk_size].astype(np.float32)  # (C, 16)

        s, ss = self.stats["state_mean"], self.stats["state_std"]
        a, as_ = self.stats["action_mean"], self.stats["action_std"]
        prop_n = (prop - s) / (ss + 1e-6)
        chunk_n = (chunk - a) / (as_ + 1e-6)

        variants = self._lang_cache[ti]
        # random paraphrase per sample == language augmentation
        pick = variants[np.random.randint(len(variants))]
        return {
            "lang_ids": torch.tensor(pick, dtype=torch.long),
            "proprio": torch.from_numpy(prop_n.astype(np.float32)),
            "chunk": torch.from_numpy(chunk_n.astype(np.float32)),
            "task": torch.tensor(ti, dtype=torch.long),
        }


if __name__ == "__main__":
    import sys

    root_dir = Path(__file__).resolve().parents[2] / "data" / "unibot" / "tasks"
    roots = sorted(p for p in root_dir.glob("G1_Dex1_*") if (p / "data").exists())
    print(f"{len(roots)} task dataset(s) under {root_dir}")
    ds = ChallengeTaskDataset(roots, stride=3)
    print(f"windows: {len(ds):,} | frames pooled: {ds.state.shape[0]:,}")
    b = ds[0]
    for k, v in b.items():
        print(f"  {k}: {tuple(v.shape)} {v.dtype}")
    print("  paraphrase[0]:", ds.paraphrases[0][:2])
    print("  state_mean[:4]:", np.round(ds.stats["state_mean"][:4], 3))
    print("  state_std[:4]: ", np.round(ds.stats["state_std"][:4], 3))

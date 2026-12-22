"""Train compact Phase Micro-Reflex Engram files (.pt) per task and phase.

For each task in `data/unibot/tasks/G1_Dex1_*`:
  1. Runs `scan_and_segment_task` to partition every demonstration episode into:
     - Phase 0 (`phase0_approach.pt`): PRE_CONTACT reach
     - Phase 1 (`phase1_grasp_and_lift.pt`): CONTACT_VERIFIED manipulation/transport
     - Phase 2 (`phase2_place_and_release.pt`): PLACE_AND_RELEASE completion
  2. Trains a compact Looped Transformer (`embed_dim=64` or `96`, `num_loops=4`,
     ~180-350 KB on disk) specialized for that phase of that task.
  3. Writes `artifacts/unibot/brain/tasks/<Task>/manifest.json` and updates
     `artifacts/unibot/brain/router_index.json`.

Usage (run after today's ongoing single-task evaluation completes):
    python -m unibot.brain.train_engrams --only G1_Dex1_OrganizeBookshelf,G1_Dex1_HangCup
    python -m unibot.brain.train_engrams --epochs 3 --embed-dim 96
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from unibot.brain.segmenter import build_phase_masks, scan_and_segment_task
from unibot.challenge_data import aggregate_stats, data_files, read_split_columns
from unibot.muscle_memory import MuscleMemoryPolicy, hash_tokens

REPO_ROOT = Path(__file__).resolve().parents[3]
BRAIN_DIR = REPO_ROOT / "artifacts" / "unibot" / "brain"
TASKS_DATA_DIR = REPO_ROOT / "data" / "unibot" / "tasks"
CACHE_DIR = REPO_ROOT / "data" / "unibot" / "cache"


class PhaseEngramDataset(Dataset):
    """Windowed BC samples restricted to one phase (0, 1, or 2) of one task.

    Anchors are frames whose phase mask equals `phase_id`; the proprio history
    and action chunk must stay inside the same episode but may straddle a
    phase boundary -- windows around the transition teach the reflex hand-off
    (approach->close, transport->open) exactly as the demos perform it.
    """

    def __init__(
        self,
        state: np.ndarray,
        action: np.ndarray,
        stats: dict[str, np.ndarray],
        phase_mask: np.ndarray,
        ep_starts: np.ndarray,
        ep_ends: np.ndarray,
        phase_id: int,
        phrases: list[str],
        proprio_horizon: int = 4,
        chunk_size: int = 8,
        stride: int = 2,
        lang_vocab: int = 512,
        lang_max_tokens: int = 12,
    ):
        self.state = state
        self.action = action
        self.stats = stats
        self.proprio_horizon = proprio_horizon
        self.chunk_size = chunk_size
        self.lang_vocab = lang_vocab
        self.lang_max_tokens = lang_max_tokens
        self._lang = [hash_tokens(p, lang_vocab, lang_max_tokens) for p in (phrases or ["task"])]

        in_phase = np.flatnonzero(phase_mask == phase_id)
        anchors = []
        for s, e in zip(ep_starts, ep_ends):
            lo = int(s) + proprio_horizon - 1
            hi = int(e) - chunk_size
            if hi < lo:
                continue
            sel = in_phase[(in_phase >= lo) & (in_phase <= hi)]
            if len(sel) and stride > 1:
                sel = sel[::stride]
            if len(sel):
                anchors.append(sel.astype(np.int64))

        self.anchor = np.concatenate(anchors) if anchors else np.zeros(0, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.anchor.shape[0])

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        t = int(self.anchor[i])
        h = self.proprio_horizon
        prop = self.state[t - h + 1 : t + 1].astype(np.float32)
        chunk = self.action[t : t + self.chunk_size].astype(np.float32)

        s, ss = self.stats["state_mean"], self.stats["state_std"]
        a, as_ = self.stats["action_mean"], self.stats["action_std"]
        prop_n = (prop - s) / (ss + 1e-6)
        chunk_n = (chunk - a) / (as_ + 1e-6)

        pick = self._lang[np.random.randint(len(self._lang))]
        return {
            "lang_ids": torch.tensor(pick, dtype=torch.long),
            "proprio": torch.from_numpy(prop_n.astype(np.float32)),
            "chunk": torch.from_numpy(chunk_n.astype(np.float32)),
        }


class VisionPhaseEngramDataset(Dataset):
    """Phase-restricted BC samples with camera frames, for vision-capable phases.

    Combines phase-mask anchoring (from the segmenter) with frame-cache reads,
    so phase-0 engrams learn to aim using the camera. Frame lookup mirrors
    `VisionTaskDataset`: source row -> nearest cache row at-or-after it.
    """

    def __init__(
        self,
        state: np.ndarray,
        action: np.ndarray,
        stats: dict[str, np.ndarray],
        phase_mask: np.ndarray,
        ep_starts: np.ndarray,
        ep_ends: np.ndarray,
        phase_id: int,
        phrases: list[str],
        cache_dir: Path = CACHE_DIR,
        task: str = "",
        camera: str = "head_stereo_left",
        proprio_horizon: int = 4,
        chunk_size: int = 8,
        stride: int = 2,
        lang_vocab: int = 512,
        lang_max_tokens: int = 12,
        image_size: int = 128,
    ):
        self.state = state
        self.action = action
        self.stats = stats
        self.proprio_horizon = proprio_horizon
        self.chunk_size = chunk_size
        self.lang_vocab = lang_vocab
        self.lang_max_tokens = lang_max_tokens
        self._lang = [hash_tokens(p, lang_vocab, lang_max_tokens) for p in (phrases or ["task"])]

        # Open the frame-cache memmap.
        cache = cache_dir / f"{task}_{camera}"
        import json as _json

        meta = _json.loads((cache / "meta.json").read_text())
        self.frame_size = int(meta["size"])
        # Use the cache's native frame size to avoid shape mismatches with vision_pos.
        self.image_size = self.frame_size
        idx = np.load(cache / "index.npz")
        self.cache_rows = np.sort(idx["rows"])
        cache_stride = int(idx["stride"]) if "stride" in idx.files else 1
        self.frames = np.memmap(
            cache / "frames.u8", dtype=np.uint8, mode="r",
            shape=(int(meta["kept_frames"]), self.frame_size, self.frame_size, 3),
        )

        # Phase-mask anchors, same as PhaseEngramDataset.
        in_phase = np.flatnonzero(phase_mask == phase_id)
        rows = []
        for s, e in zip(ep_starts, ep_ends):
            lo = int(s) + proprio_horizon - 1
            hi = int(e) - chunk_size
            if hi < lo:
                continue
            sel = in_phase[(in_phase >= lo) & (in_phase <= hi)]
            if len(sel) and stride > 1:
                sel = sel[::stride]
            rows.extend(sel.tolist())

        # Map each source row to a cache row.
        anchor_rows: list[int] = []
        anchor_cidx: list[int] = []
        if len(rows):
            rows_arr = np.array(rows, dtype=np.int64)
            j = np.searchsorted(self.cache_rows, rows_arr)
            j = np.clip(j, 0, len(self.cache_rows) - 1)
            ok = (
                (self.cache_rows[j] >= rows_arr)
                & (self.cache_rows[j] - rows_arr < max(cache_stride, 1) * 2)
            )
            for r, cj in zip(rows_arr[ok], j[ok]):
                anchor_rows.append(int(r))
                anchor_cidx.append(int(cj))

        self.anchor_rows = np.array(anchor_rows, dtype=np.int64)
        self.anchor_cidx = np.array(anchor_cidx, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.anchor_rows.shape[0])

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        r = int(self.anchor_rows[i])
        cidx = int(self.anchor_cidx[i])
        h = self.proprio_horizon
        prop = self.state[r - h + 1 : r + 1].astype(np.float32)
        chunk = self.action[r : r + self.chunk_size].astype(np.float32)

        img = np.asarray(self.frames[cidx], dtype=np.float32) / 255.0  # (H,W,3)
        img = np.transpose(img, (2, 0, 1))                              # (3,H,W)

        s, ss = self.stats["state_mean"], self.stats["state_std"]
        a, as_ = self.stats["action_mean"], self.stats["action_std"]
        prop_n = (prop - s) / (ss + 1e-6)
        chunk_n = (chunk - a) / (as_ + 1e-6)

        pick = self._lang[np.random.randint(len(self._lang))]
        return {
            "lang_ids": torch.tensor(pick, dtype=torch.long),
            "proprio": torch.from_numpy(prop_n.astype(np.float32)),
            "chunk": torch.from_numpy(chunk_n.astype(np.float32)),
            "frames": torch.from_numpy(img.astype(np.float32)),
        }


def train_phase_engram(
    ds: PhaseEngramDataset,
    out_path: Path,
    task_name: str,
    phase_id: int,
    embed_dim: int = 96,
    num_loops: int = 4,
    epochs: int = 3,
    batch_size: int = 128,
    lr: float = 4e-4,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Train one phase micro-reflex .pt file and save in half/compact format."""
    if len(ds) < 16:
        return {"skipped": True, "samples": len(ds)}

    n_val = max(8, int(len(ds) * 0.08))
    n_train = max(8, len(ds) - n_val)
    tr_idx = list(range(0, n_train))
    va_idx = list(range(n_train, len(ds)))

    train_loader = DataLoader(
        ds,
        batch_size=min(batch_size, n_train),
        sampler=torch.utils.data.SubsetRandomSampler(tr_idx),
        drop_last=False,
    )
    val_loader = DataLoader(
        ds,
        batch_size=min(batch_size, len(va_idx)),
        sampler=torch.utils.data.SubsetRandomSampler(va_idx),
    )

    model = MuscleMemoryPolicy(
        action_chunk_size=ds.chunk_size,
        proprio_horizon=ds.proprio_horizon,
        num_loops=num_loops,
        embed_dim=embed_dim,
        use_vision=False,
        lang_vocab=ds.lang_vocab,
        lang_max_tokens=ds.lang_max_tokens,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = len(train_loader)
    total_steps = max(1, steps_per_epoch * epochs)
    log_every = max(1, steps_per_epoch // 5)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=total_steps, pct_start=0.1
    )
    huber_loss = nn.HuberLoss(delta=1.0)
    asd = torch.tensor(ds.stats["action_std"], device=device)

    print(
        f"    [{task_name}] phase {phase_id} (proprio): start | samples={len(ds)} train={n_train} val={len(va_idx)} "
        f"epochs={epochs} steps/ep={steps_per_epoch}",
        flush=True,
    )

    best_vh = float("inf")
    best_mae = float("inf")
    global_step = 0
    for epoch in range(epochs):
        model.train()
        run_loss = 0.0
        for step, b in enumerate(train_loader, 1):
            lang = b["lang_ids"].to(device)
            prop = b["proprio"].to(device)
            tgt = b["chunk"].to(device)
            pred, conf = model(lang, prop)
            loss = huber_loss(pred, tgt)
            with torch.no_grad():
                per = nn.functional.huber_loss(pred, tgt, reduction="none").mean(dim=(1, 2))
                conf_tgt = (per <= per.median().float()).float()
            loss = loss + 0.2 * nn.functional.binary_cross_entropy(conf.squeeze(-1), conf_tgt)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            run_loss += float(loss.item())
            global_step += 1
            if step == 1 or step % log_every == 0 or step == steps_per_epoch:
                pct = (global_step / total_steps) * 100.0
                print(
                    f"      p{phase_id} ep {epoch+1}/{epochs} step {step}/{steps_per_epoch} "
                    f"({pct:5.1f}%) loss {loss.item():.4f}",
                    flush=True,
                )

        model.eval()
        vh, vmae, n = 0.0, 0.0, 0
        with torch.no_grad():
            for b in val_loader:
                pred, _ = model(b["lang_ids"].to(device), b["proprio"].to(device))
                tgt = b["chunk"].to(device)
                vh += nn.functional.huber_loss(pred, tgt, reduction="sum").item()
                vmae += ((pred - tgt) * asd).abs().sum().item()
                n += tgt.numel()
        vh, vmae = vh / max(n, 1), vmae / max(n, 1)
        tr_loss = run_loss / max(steps_per_epoch, 1)
        improved = vh < best_vh
        if improved:
            best_vh = vh
            best_mae = vmae
            out_path.parent.mkdir(parents=True, exist_ok=True)
            # fp16-compressed weights: an engram is one phase of one task, so
            # half precision is free precision-wise and halves the file (~150-450
            # KB), keeping the whole 32-task brain under ~30 MB on disk.
            half_sd = {k: v.half() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "model": half_sd,
                    "config": {
                        "action_chunk_size": ds.chunk_size,
                        "proprio_horizon": ds.proprio_horizon,
                        "num_loops": num_loops,
                        "embed_dim": embed_dim,
                        "use_vision": False,
                        "lang_vocab": ds.lang_vocab,
                        "lang_max_tokens": ds.lang_max_tokens,
                        "half_saved": True,
                        "task": task_name,
                        "phase_id": phase_id,
                    },
                    "stats": {k: np.asarray(v, dtype=np.float32) for k, v in ds.stats.items()},
                    "val_huber": best_vh,
                    "val_mae_rad": best_mae,
                },
                out_path,
            )
        print(
            f"      p{phase_id} ep {epoch+1}/{epochs} done | train {tr_loss:.4f} val_huber {vh:.5f} "
            f"val_mae {vmae:.5f}{' *best' if improved else ''}",
            flush=True,
        )

    return {
        "samples": len(ds),
        "val_huber": round(best_vh, 5),
        "val_mae_rad": round(best_mae, 5),
        "size_kb": round(out_path.stat().st_size / 1024, 1) if out_path.exists() else 0.0,
    }


def train_vision_phase_engram(
    ds: VisionPhaseEngramDataset,
    out_path: Path,
    task_name: str,
    phase_id: int,
    embed_dim: int = 64,
    num_loops: int = 4,
    epochs: int = 3,
    batch_size: int = 64,
    lr: float = 4e-4,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Train one vision-capable phase engram (use_vision=True) in fp16."""
    if len(ds) < 16:
        return {"skipped": True, "samples": len(ds)}

    n_val = max(8, int(len(ds) * 0.08))
    n_train = max(8, len(ds) - n_val)
    tr_idx = list(range(0, n_train))
    va_idx = list(range(n_train, len(ds)))

    train_loader = DataLoader(
        ds,
        batch_size=min(batch_size, n_train),
        sampler=torch.utils.data.SubsetRandomSampler(tr_idx),
        drop_last=False,
    )
    val_loader = DataLoader(
        ds,
        batch_size=min(batch_size, len(va_idx)),
        sampler=torch.utils.data.SubsetRandomSampler(va_idx),
    )

    model = MuscleMemoryPolicy(
        action_chunk_size=ds.chunk_size,
        proprio_horizon=ds.proprio_horizon,
        num_loops=num_loops,
        embed_dim=embed_dim,
        use_vision=True,
        num_cameras=1,
        image_size=ds.image_size,
        patch_size=16,
        lang_vocab=ds.lang_vocab,
        lang_max_tokens=ds.lang_max_tokens,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = len(train_loader)
    total_steps = max(1, steps_per_epoch * epochs)
    log_every = max(1, steps_per_epoch // 5)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=total_steps, pct_start=0.1
    )
    huber_loss = nn.HuberLoss(delta=1.0)
    asd = torch.tensor(ds.stats["action_std"], device=device)

    print(
        f"    [{task_name}] phase {phase_id} (vision): start | samples={len(ds)} train={n_train} val={len(va_idx)} "
        f"epochs={epochs} steps/ep={steps_per_epoch} img={ds.image_size}",
        flush=True,
    )

    best_vh = float("inf")
    best_mae = float("inf")
    global_step = 0
    for epoch in range(epochs):
        model.train()
        run_loss = 0.0
        for step, b in enumerate(train_loader, 1):
            lang = b["lang_ids"].to(device)
            prop = b["proprio"].to(device)
            frames = b["frames"].to(device).unsqueeze(1)  # (B, 1, 3, H, W)
            tgt = b["chunk"].to(device)
            pred, conf = model(lang, prop, frames=frames)
            loss = huber_loss(pred, tgt)
            with torch.no_grad():
                per = nn.functional.huber_loss(pred, tgt, reduction="none").mean(dim=(1, 2))
                conf_tgt = (per <= per.median().float()).float()
            loss = loss + 0.2 * nn.functional.binary_cross_entropy(conf.squeeze(-1), conf_tgt)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            run_loss += float(loss.item())
            global_step += 1
            if step == 1 or step % log_every == 0 or step == steps_per_epoch:
                pct = (global_step / total_steps) * 100.0
                print(
                    f"      p{phase_id} ep {epoch+1}/{epochs} step {step}/{steps_per_epoch} "
                    f"({pct:5.1f}%) loss {loss.item():.4f}",
                    flush=True,
                )

        model.eval()
        vh, vmae, n = 0.0, 0.0, 0
        with torch.no_grad():
            for b in val_loader:
                pred, _ = model(
                    b["lang_ids"].to(device),
                    b["proprio"].to(device),
                    frames=b["frames"].to(device).unsqueeze(1),
                )
                tgt = b["chunk"].to(device)
                vh += nn.functional.huber_loss(pred, tgt, reduction="sum").item()
                vmae += ((pred - tgt) * asd).abs().sum().item()
                n += tgt.numel()
        vh, vmae = vh / max(n, 1), vmae / max(n, 1)
        tr_loss = run_loss / max(steps_per_epoch, 1)
        improved = vh < best_vh
        if improved:
            best_vh = vh
            best_mae = vmae
            out_path.parent.mkdir(parents=True, exist_ok=True)
            half_sd = {k: v.half() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "model": half_sd,
                    "config": {
                        "action_chunk_size": ds.chunk_size,
                        "proprio_horizon": ds.proprio_horizon,
                        "num_loops": num_loops,
                        "embed_dim": embed_dim,
                        "use_vision": True,
                        "num_cameras": 1,
                        "image_size": ds.image_size,
                        "patch_size": 16,
                        "lang_vocab": ds.lang_vocab,
                        "lang_max_tokens": ds.lang_max_tokens,
                        "half_saved": True,
                        "task": task_name,
                        "phase_id": phase_id,
                    },
                    "stats": {k: np.asarray(v, dtype=np.float32) for k, v in ds.stats.items()},
                    "val_huber": best_vh,
                    "val_mae_rad": best_mae,
                },
                out_path,
            )
        print(
            f"      p{phase_id} ep {epoch+1}/{epochs} done | train {tr_loss:.4f} val_huber {vh:.5f} "
            f"val_mae {vmae:.5f}{' *best' if improved else ''}",
            flush=True,
        )

    return {
        "samples": len(ds),
        "val_huber": round(best_vh, 5),
        "val_mae_rad": round(best_mae, 5),
        "size_kb": round(out_path.stat().st_size / 1024, 1) if out_path.exists() else 0.0,
    }


def build_router_index(brain_dir: Path) -> Path:
    """Write `router_index.json` mapping all 32 tasks and their phrases to engram folders."""
    slugs_file = REPO_ROOT / "scripts" / "task_slugs.json"
    tasks_index = {}
    if slugs_file.exists():
        raw = json.loads(slugs_file.read_text()).get("tasks", {})
        for slug, info in raw.items():
            repo = info["repo"]
            tdir = brain_dir / "tasks" / repo
            manifest_path = tdir / "manifest.json"
            has_engrams = any(tdir.glob("phase*.pt")) if tdir.exists() else False
            tasks_index[repo] = {
                "slug": slug,
                "task_id": info.get("task_id"),
                "en_name": info.get("en_name"),
                "difficulty": info.get("difficulty"),
                "phrases": info.get("extra_phrases", []),
                "task_dir": f"tasks/{repo}",
                "manifest": f"tasks/{repo}/manifest.json" if manifest_path.exists() else None,
                "has_engrams": has_engrams,
            }
    out = brain_dir / "router_index.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tasks": tasks_index}, indent=2, sort_keys=True))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-root", default=str(TASKS_DATA_DIR))
    ap.add_argument("--brain-dir", default=str(BRAIN_DIR))
    ap.add_argument("--only", default="", help="comma-separated task names")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--embed-dim", type=int, default=64)
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--lang-vocab", type=int, default=512)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--vision-phases", default="0,1,2",
                    help="comma-separated phase ids to train with vision when a frame cache exists (e.g. 0,1,2 or all). Defaults to 0,1,2.")
    ap.add_argument("--force", action="store_true",
                    help="retrain phases even if a vision engram was wired in")
    args = ap.parse_args()

    if args.vision_phases.strip().lower() == "all":
        vision_phase_ids = {0, 1, 2}
    else:
        vision_phase_ids = {int(x.strip()) for x in args.vision_phases.split(",") if x.strip()}

    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    roots = sorted(p for p in Path(args.tasks_root).glob("G1_Dex1_*") if (p / "data").exists())
    if args.only:
        keep = {t.strip() for t in args.only.split(",") if t.strip()}
        roots = [p for p in roots if p.name in keep]

    brain_dir = Path(args.brain_dir)
    for root in roots:
        t0 = time.time()
        manifest, segments, phase_mask = scan_and_segment_task(root)
        cols = read_split_columns(data_files(root))
        state = cols["state"]
        action = cols["action"]
        ep = cols["episode_index"]
        bounds = np.flatnonzero(np.diff(ep)) + 1
        ep_starts = np.concatenate([[0], bounds])
        ep_ends = np.concatenate([bounds, [len(ep)]])
        stats = aggregate_stats([root])

        tdir = brain_dir / "tasks" / root.name
        tdir.mkdir(parents=True, exist_ok=True)

        # Preserve wired-in vision engrams: if a previous manifest marked a
        # phase uses_vision and its file exists, keep both unless --force.
        old_manifest_path = tdir / "manifest.json"
        skip_phases: set[int] = set()
        if old_manifest_path.exists() and not args.force:
            try:
                old = json.loads(old_manifest_path.read_text())
                for ph in old.get("phases", []):
                    if ph.get("uses_vision") and (tdir / ph["engram_file"]).exists():
                        skip_phases.add(ph["id"])
            except (json.JSONDecodeError, OSError):
                pass

        for phase_info in manifest["phases"]:
            pid = phase_info["id"]
            pfile = tdir / phase_info["engram_file"]
            manifest_wants_vision = bool(phase_info.get("uses_vision"))
            cache_exists = (CACHE_DIR / f"{root.name}_head_stereo_left").exists()
            want_vision = cache_exists and (pid in vision_phase_ids or manifest_wants_vision)

            if pid in skip_phases:
                phase_info["uses_vision"] = True
                phase_info["metrics"] = {"skipped": True, "reason": "vision engram preserved"}
                print(f"  [{root.name}] phase {pid}: keeping vision engram {pfile.name}",
                      flush=True)
                continue

            if want_vision:
                ds = VisionPhaseEngramDataset(
                    state=state,
                    action=action,
                    stats=stats,
                    phase_mask=phase_mask,
                    ep_starts=ep_starts,
                    ep_ends=ep_ends,
                    phase_id=pid,
                    phrases=manifest["phrases"],
                    cache_dir=CACHE_DIR,
                    task=root.name,
                    camera="head_stereo_left",
                    stride=args.stride,
                    lang_vocab=args.lang_vocab,
                    image_size=args.image_size if hasattr(args, "image_size") else 128,
                )
                metrics = train_vision_phase_engram(
                    ds=ds,
                    out_path=pfile,
                    task_name=root.name,
                    phase_id=pid,
                    embed_dim=args.embed_dim,
                    num_loops=args.loops,
                    epochs=args.epochs,
                    batch_size=max(32, args.batch_size // 2),
                    lr=args.lr,
                    device=device,
                )
                phase_info["uses_vision"] = True
            else:
                if (pid in vision_phase_ids or manifest_wants_vision) and not cache_exists:
                    print(
                        f"  [{root.name}] phase {pid}: no frame cache, falling back to proprio",
                        flush=True,
                    )
                ds = PhaseEngramDataset(
                    state=state,
                    action=action,
                    stats=stats,
                    phase_mask=phase_mask,
                    ep_starts=ep_starts,
                    ep_ends=ep_ends,
                    phase_id=pid,
                    phrases=manifest["phrases"],
                    stride=args.stride,
                    lang_vocab=args.lang_vocab,
                )
                metrics = train_phase_engram(
                    ds=ds,
                    out_path=pfile,
                    task_name=root.name,
                    phase_id=pid,
                    embed_dim=args.embed_dim,
                    num_loops=args.loops,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    device=device,
                )
                phase_info["uses_vision"] = False

            phase_info["metrics"] = metrics
            print(
                f"  [{root.name}] phase {pid} ({phase_info['name']}): {metrics}",
                flush=True,
            )

        (tdir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"completed {root.name} in {time.time() - t0:.1f}s", flush=True)

    idx_path = build_router_index(brain_dir)
    print(f"updated router index -> {idx_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

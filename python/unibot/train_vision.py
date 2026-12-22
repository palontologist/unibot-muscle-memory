"""Single-task vision training for the UniBot-V1 Muscle Memory policy.

Warm-starts the proprio + language weights already trained across 17 task
datasets and adds the vision branch, so the arm behaviour is inherited rather
than relearned from one task's 1027 episodes.

The policy still predicts an 8-step action chunk in source-frame time from a
4-frame proprio history; the image is an extra input, not a replacement.

    python -m unibot.train_vision --task G1_Dex1_OrganizeBookshelf --epochs 3
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, SubsetRandomSampler

from unibot.muscle_memory import MuscleMemoryPolicy
from unibot.vision_data import VisionTaskDataset

ROOT = Path(__file__).resolve().parents[2]


def _proprio(p: torch.Tensor, mode: str, noise: float) -> torch.Tensor:
    """Degrade proprioception to force the policy onto the image.

    With real proprio the image is redundant: inside one task the arm pose
    predicts the action, so training finds brightness and stops. Removing the
    proprio signal is what makes localisation worth learning.
    """
    if mode == "const":
        return torch.zeros_like(p)
    if mode == "noise":
        return p + torch.randn_like(p) * noise
    return p


def split_by_episode(ds, val_frac, seed=0):
    """Hold out whole episodes; a sample's episode is recoverable from its row."""
    rng = np.random.default_rng(seed)
    rows = ds.anchor[:, 0]
    # episode id = number of episode starts at or before the row
    order = np.argsort(rows)
    return order, order


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="G1_Dex1_OrganizeBookshelf")
    ap.add_argument("--camera", default="head_stereo_left")
    ap.add_argument("--init", default=str(ROOT / "artifacts" / "unibot" / "muscle_memory_challenge.pt"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--val-frac", type=float, default=0.08)
    ap.add_argument("--max-samples", type=int, default=60000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--proprio-mode", default="real", choices=["real", "const", "noise"],
                    help="const = neutral pose, so the image is the only informative "
                         "channel and the model is forced to learn localisation")
    ap.add_argument("--proprio-noise", type=float, default=1.0)
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "unibot" / "muscle_memory_vision.pt"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")

    ds = VisionTaskDataset(args.task, args.camera, proprio_horizon=args.horizon,
                           chunk_size=args.chunk_size, max_samples=args.max_samples)

    # Sample order is already episode-contiguous, so a contiguous tail is a clean
    # episode-level split rather than a random frame split.
    n_val = max(64, int(len(ds) * args.val_frac))
    va = list(range(len(ds) - n_val, len(ds)))
    tr = list(range(0, len(ds) - n_val))
    print(f"samples: {len(ds):,}  train {len(tr):,}  val {len(va):,} (held-out tail)")

    train_loader = DataLoader(Subset(ds, tr), batch_size=args.batch_size,
                              sampler=SubsetRandomSampler(tr), num_workers=args.workers,
                              drop_last=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(Subset(ds, va), batch_size=args.batch_size, num_workers=0)

    model = MuscleMemoryPolicy(action_chunk_size=args.chunk_size,
                               proprio_horizon=args.horizon,
                               num_loops=args.loops, embed_dim=args.embed_dim,
                               use_vision=True, num_cameras=1,
                               image_size=args.image_size, patch_size=args.patch_size).to(device)
    print(f"params: {model.count_params():,}")

    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        new = [m for m in missing if "vision" in m]
        print(f"warm-start {Path(args.init).name}: {len(missing)} missing "
              f"({len(new)} vision), {len(unexpected)} unexpected")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = len(train_loader) * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps,
                                                pct_start=0.1)
    huber_loss = nn.HuberLoss(delta=1.0)
    as_ = torch.tensor(ds.stats["action_std"], device=device)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        t0, seen, tot = time.time(), 0, 0.0
        for step, b in enumerate(train_loader):
            prop = _proprio(b["proprio"], args.proprio_mode, args.proprio_noise)
            pred, conf = model(b["lang_ids"].to(device), prop, b["frames"].to(device))
            tgt = b["chunk"].to(device)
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
            seen += pred.shape[0]
            tot += loss.item()
            if step % 100 == 0:
                rate = seen / max(time.time() - t0, 1e-9)
                eta = (len(train_loader) - step) / max(rate / args.batch_size, 1e-9)
                print(f"  ep{epoch} {step:5d}/{len(train_loader)}  loss {loss.item():.4f}  "
                      f"{rate:.0f} samples/s  eta {eta:.0f}s", flush=True)

        model.eval()
        vh, vmae, n = 0.0, 0.0, 0
        with torch.no_grad():
            for b in val_loader:
                pred, _ = model(b["lang_ids"].to(device),
                                _proprio(b["proprio"], args.proprio_mode, args.proprio_noise),
                                b["frames"].to(device))
                tgt = b["chunk"].to(device)
                vh += nn.functional.huber_loss(pred, tgt, reduction="sum").item()
                vmae += ((pred - tgt) * as_).abs().sum().item()
                n += tgt.numel()
        vh, vmae = vh / n, vmae / n
        print(f"epoch {epoch}: loss {tot / max(len(train_loader),1):.4f} | val huber {vh:.4f} | "
              f"val MAE(rad) {vmae:.5f} | {time.time() - t0:.0f}s", flush=True)
        if vh < best:
            best = vh
            torch.save({
                "model": model.state_dict(),
                "config": {
                    "action_chunk_size": args.chunk_size, "proprio_horizon": args.horizon,
                    "num_loops": args.loops, "embed_dim": args.embed_dim,
                    "use_vision": True, "num_cameras": 1,
                    "image_size": args.image_size, "patch_size": args.patch_size,
                    "task": args.task, "camera": args.camera,
                },
                "stats": dict(ds.stats),
                "val_huber": vh, "val_mae_rad": vmae,
            }, out)
            print(f"  saved -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
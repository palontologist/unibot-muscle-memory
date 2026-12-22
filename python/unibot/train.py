"""Behavior-cloning trainer for the Muscle Memory policy.

CPU-friendly by design: the looped trunk keeps the model small, so a pilot
run on one dual-arm dataset (413k frames) is minutes per epoch without a GPU.
The same script runs unmodified on GPU.

    python -m unibot.train --epochs 3

Outputs checkpoint to artifacts/unibot/muscle_memory_<dataset>.pt
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from unibot.dataset import UnibotWindowDataset, load_stats
from unibot.muscle_memory import MuscleMemoryPolicy

ROOT = Path(__file__).resolve().parents[2]


def split_episodes(n_ep: int, val_frac: float = 0.1, seed: int = 0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_ep)
    n_val = max(1, int(n_ep * val_frac))
    return sorted(perm[n_val:].tolist()), sorted(perm[:n_val].tolist())


def evaluate(model, loader, stats, device):
    model.eval()
    huber, mae_raw, n = 0.0, 0.0, 0
    am = torch.tensor(stats["action_mean"], device=device)
    as_ = torch.tensor(stats["action_std"], device=device)
    with torch.no_grad():
        for b in loader:
            lang = b["lang_ids"].to(device)
            prop = b["proprio"].to(device)
            tgt = b["chunk"].to(device)
            pred, _ = model(lang, prop)
            huber += nn.functional.huber_loss(pred, tgt, reduction="sum").item()
            err = (pred - tgt) * as_
            mae_raw += err.abs().sum().item()
            n += tgt.numel()
    return huber / n, mae_raw / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "data" / "unibot" / "diversemamanual_dual128"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--stride", type=int, default=1, help="1 = every frame")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading {args.dataset}")
    train_ds = UnibotWindowDataset(args.dataset, proprio_horizon=args.horizon,
                                   chunk_size=args.chunk_size, stride=args.stride)
    stats = load_stats(Path(args.dataset))

    # group windows by episode via the global row index stored on each sample
    from collections import defaultdict
    ep_windows = defaultdict(list)
    # samples holds (t, end); recover episode by ep_idx stored on dataset
    for i, (t, _e) in enumerate(train_ds.samples):
        ep_windows[int(train_ds.ep_idx[t])].append(i)
    eps = sorted(ep_windows)
    tr_eps, va_eps = split_episodes(len(eps))
    tr_idx = [i for e in tr_eps for i in ep_windows[e]]
    va_idx = [i for e in va_eps for i in ep_windows[e]]
    print(f"episodes: {len(eps)} (train {len(tr_eps)} / val {len(va_eps)}) | "
          f"windows: {len(tr_idx)} train / {len(va_idx)} val")

    train_loader = DataLoader(Subset(train_ds, tr_idx), batch_size=args.batch_size,
                              shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(Subset(train_ds, va_idx), batch_size=1024,
                            shuffle=False, num_workers=0)

    model = MuscleMemoryPolicy(action_chunk_size=args.chunk_size,
                               proprio_horizon=args.horizon,
                               num_loops=args.loops,
                               embed_dim=args.embed_dim).to(device)
    print(f"params: {model.count_params():,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=len(train_loader) * args.epochs, pct_start=0.1
    )
    huber = nn.HuberLoss(delta=1.0)

    ds_name = Path(args.dataset).name
    out = Path(args.out) if args.out else ROOT / "artifacts" / "unibot" / f"muscle_memory_{ds_name}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)

    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        t0, seen, tot = time.time(), 0, 0.0
        for step, b in enumerate(train_loader):
            lang = b["lang_ids"].to(device)
            prop = b["proprio"].to(device)
            tgt = b["chunk"].to(device)

            pred, conf = model(lang, prop)
            loss = huber(pred, tgt)

            # instinct gate: confidence = "this chunk is trustworthy"
            with torch.no_grad():
                per = nn.functional.huber_loss(pred, tgt, reduction="none").mean(dim=(1, 2))
                conf_tgt = (per <= per.median().float()).float()
            conf_loss = nn.functional.binary_cross_entropy(conf.squeeze(-1), conf_tgt)
            loss = loss + 0.2 * conf_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            seen += lang.shape[0]
            tot += loss.item()
            if step % 100 == 0:
                print(f"  ep{epoch} {step:5d}/{len(train_loader)}  loss {loss.item():.4f}  "
                      f"({seen / max(time.time() - t0, 1e-6):.0f} samples/s)")
        val_h, val_mae = evaluate(model, val_loader, stats, device)
        print(f"epoch {epoch}: train {tot / max(len(train_loader), 1):.4f} | "
              f"val huber(norm) {val_h:.4f} | val MAE(rad) {val_mae:.5f} | "
              f"{time.time() - t0:.0f}s")
        if val_h < best:
            best = val_h
            torch.save({
                "model": model.state_dict(),
                "config": {
                    "action_chunk_size": args.chunk_size,
                    "proprio_horizon": args.horizon,
                    "num_loops": args.loops,
                    "embed_dim": args.embed_dim,
                    "use_vision": False,
                    "dataset": str(args.dataset),
                },
                "stats": stats,
                "val_huber": val_h,
                "val_mae_rad": val_mae,
            }, out)
            print(f"  saved -> {out}")


if __name__ == "__main__":
    main()

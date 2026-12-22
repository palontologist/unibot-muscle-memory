"""Multi-task behavior cloning for the Muscle Memory policy.

Pools the UniBot-V1 challenge task datasets (unitreerobotics/G1_Dex1_*) and
trains one policy across all of them, conditioned on the task instruction.

Two things this does that the single-dataset pilot could not:

  * a single global z-score, pooled across tasks by the law of total variance.
    Per-dataset normalization is not available at inference -- the evaluator
    supplies a sentence, not a task id -- so the transform must be
    task-independent.
  * episode-level train/val splitting, stratified per task, so a task with more
    episodes cannot dominate the split and val never sees an episode it trained on.

    python -m unibot.train_challenge --epochs 3 --stride 4
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from unibot.challenge_data import ChallengeTaskDataset
from unibot.muscle_memory import MuscleMemoryPolicy

ROOT = Path(__file__).resolve().parents[2]


def discover(tasks_root: Path, max_tasks: int | None, only: list[str] | None):
    roots = sorted(p for p in tasks_root.glob("G1_Dex1_*") if (p / "data").exists())
    if only:
        keep = set(only)
        roots = [p for p in roots if p.name in keep]
    if max_tasks:
        roots = roots[:max_tasks]
    return roots


def split_by_episode(ds: ChallengeTaskDataset, val_frac: float, seed: int):
    """Stratified per task: hold out whole episodes, never whole tasks."""
    rng = np.random.default_rng(seed)
    val_ep = np.zeros(ds.anchor_ep.max() + 1, dtype=bool)
    for ti in range(len(ds.roots)):
        eps = np.unique(ds.anchor_ep[ds.anchor_task == ti])
        if len(eps) == 0:
            continue
        k = max(1, int(round(len(eps) * val_frac)))
        val_ep[rng.choice(eps, size=k, replace=False)] = True
    is_val = val_ep[ds.anchor_ep]
    tr = np.flatnonzero(~is_val)
    va = np.flatnonzero(is_val)
    return tr, va


@torch.no_grad()
def evaluate(model, loader, ds, device, per_task: bool):
    """Returns (val huber on z-scored targets, MAE in raw joint units, per-task dict)."""
    model.eval()
    am = torch.tensor(ds.stats["action_mean"], device=device)
    asd = torch.tensor(ds.stats["action_std"], device=device)
    huber, mae, n = 0.0, 0.0, 0
    task_mae: dict[int, list[float]] = {}
    for b in loader:
        lang = b["lang_ids"].to(device)
        prop = b["proprio"].to(device)
        tgt = b["chunk"].to(device)
        pred, _ = model(lang, prop)
        huber += nn.functional.huber_loss(pred, tgt, reduction="sum").item()
        err = ((pred - tgt) * asd).abs()
        mae += err.sum().item()
        n += tgt.numel()
        if per_task:
            for t in b["task"].unique():
                m = (b["task"] == t).to(device)
                task_mae.setdefault(int(t), []).append(err[m].mean().item())
    return huber / n, mae / n, {k: float(np.mean(v)) for k, v in task_mae.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-root", default=str(ROOT / "data" / "unibot" / "tasks"))
    ap.add_argument("--only", default="", help="comma-separated dataset names")
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--val-frac", type=float, default=0.08)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--init", default="", help="warm-start weights from this checkpoint")
    ap.add_argument("--val-batch", type=int, default=256)
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "unibot" / "muscle_memory_challenge.pt"))
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    only = [t for t in args.only.split(",") if t] or None

    roots = discover(Path(args.tasks_root), args.max_tasks or None, only)
    if not roots:
        raise SystemExit(f"no task datasets under {args.tasks_root}")
    print(f"{len(roots)} task dataset(s); building windows (stride {args.stride}) ...")

    ds = ChallengeTaskDataset(roots, proprio_horizon=args.horizon,
                              chunk_size=args.chunk_size, stride=args.stride)
    tr, va = split_by_episode(ds, args.val_frac, seed=0)
    print(f"windows: {len(ds):,}  train {len(tr):,}  val {len(va):,}  "
          f"({len(np.unique(ds.anchor_ep)):,} episodes, "
          f"{ds.stats['frame_count']:,.0f} pooled frames)")

    train_loader = DataLoader(ds, batch_size=args.batch_size, sampler=torch.utils.data.SubsetRandomSampler(tr),
                              num_workers=args.workers, drop_last=True)
    val_loader = DataLoader(ds, batch_size=args.val_batch,
                            sampler=torch.utils.data.SubsetRandomSampler(va),
                            num_workers=args.workers)

    model = MuscleMemoryPolicy(action_chunk_size=args.chunk_size,
                               proprio_horizon=args.horizon,
                               num_loops=args.loops,
                               embed_dim=args.embed_dim,
                               use_vision=False).to(device)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        print(f"warm-started from {args.init} (val_mae_rad {ck.get('val_mae_rad'):.5f}) "
              f"missing={list(missing)} unexpected={list(unexpected)}")
    print(f"params: {model.count_params():,}  device: {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = len(train_loader) * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=steps, pct_start=0.1)
    huber_loss = nn.HuberLoss(delta=1.0)
    out = Path(args.out)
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
            seen += lang.shape[0]
            tot += loss.item()
            if step % 200 == 0:
                rate = seen / max(time.time() - t0, 1e-6)
                eta = (len(train_loader) - step) / max(rate / args.batch_size, 1e-9)
                print(f"  ep{epoch} {step:5d}/{len(train_loader)}  loss {loss.item():.4f}  "
                      f"{rate:.0f} samples/s  eta {eta:.0f}s", flush=True)

        vh, vmae, per_task = evaluate(model, val_loader, ds, device, per_task=True)
        print(f"epoch {epoch}: loss {tot/max(len(train_loader),1):.4f} | val huber {vh:.4f} | "
              f"val MAE(rad) {vmae:.5f} | {time.time()-t0:.0f}s")
        print("  per-task val MAE: " + ", ".join(
            f"{ds.roots[t].name.replace('G1_Dex1_','')}={m:.4f}"
            for t, m in sorted(per_task.items())))
        if vh < best:
            best = vh
            torch.save({
                "model": model.state_dict(),
                "config": {
                    "action_chunk_size": args.chunk_size,
                    "proprio_horizon": args.horizon,
                    "num_loops": args.loops,
                    "embed_dim": args.embed_dim,
                    "use_vision": False,
                    "tasks": [p.name for p in roots],
                },
                "stats": {k: v for k, v in ds.stats.items()},
                "val_huber": vh,
                "val_mae_rad": vmae,
            }, out)
            print(f"  saved -> {out}")


if __name__ == "__main__":
    main()

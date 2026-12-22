"""Phase-0 Residual Aim Adapter: bend a blind/phase-0 engram toward the
visually localized target (OrganizeBookshelf-first, generalizable).

Inputs  (per sample):
  - YOLO box features: [u,v,w,h,conf] normalized (5)
  - visual crop embedding: tiny CNN over 32x32 RGB crop around box (-> 32)
  - task embedding (32 tasks -> 16)
  - current arm/gripper state_now (16)
  - base phase-0 action chunk from engram (8,16) flattened (128)

Output:
  - Δchunk (8,16) added to base chunk, bounded by ±CLAMP (default 0.25 rad)

Trains on demo-aligned samples (grasp_map annotations: box + state_now at
approach row, demo action chunk at row). Keeps the 96 blind engrams as the
motor core; adapter only bends reach toward the localized target.

Usage:
  PYTHONPATH=$PWD/python .venv/bin/python -m unibot.brain.aim_adapter train \\
      --task G1_Dex1_OrganizeBookshelf --epochs 40
"""
from __future__ import annotations

import argparse, json, math, os, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
BRAIN_DIR = REPO_ROOT / "artifacts" / "unibot" / "brain"
GRASP_DIR = BRAIN_DIR / "grasp_map"
TASKS_DATA = REPO_ROOT / "data" / "unibot" / "tasks"
OUT_DIR = BRAIN_DIR / "aim_adapter"

CLAMP = 0.25
TASKS_32 = []  # filled lazily


def _task_list():
    global TASKS_32
    if TASKS_32:
        return TASKS_32
    idx = BRAIN_DIR / "router_index.json"
    if idx.exists():
        try:
            TASKS_32 = list(json.loads(idx.read_text()).get("tasks", {}).keys())
        except Exception:
            TASKS_32 = []
    if not TASKS_32:
        TASKS_32 = sorted([p.name for p in (BRAIN_DIR / "tasks").glob("G1_Dex1_*") if p.is_dir()])
    return TASKS_32


def task_id(task: str) -> int:
    tl = _task_list()
    if task in tl:
        return tl.index(task)
    short = task.replace("G1_Dex1_", "")
    for i, t in enumerate(tl):
        if short in t:
            return i
    return 0


def pick_box(boxes: list[dict], task: str) -> dict | None:
    from unibot.brain.grasp_map import pick_box as _pb
    return _pb(boxes, task)


def box_feat(box: dict, img_wh):
    x1, y1, x2, y2 = box["xyxy"]
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    W, H = img_wh
    u = (x1 + x2) / 2.0 / W; v = (y1 + y2) / 2.0 / H
    return np.array([u, v, w / W, h / H, float(box.get("conf", 0.0))], np.float32)


def crop_tensor(frame_path: Path, box: dict, size=32):
    try:
        im = Image.open(frame_path).convert("RGB")
        x1, y1, x2, y2 = [float(v) for v in box["xyxy"]]
        # expand
        w, h = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        s = max(w, h) * 1.6 + 4
        x1, y1, x2, y2 = cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(im.width, int(x2)), min(im.height, int(y2))
        if x2 <= x1 + 1 or y2 <= y1 + 1:
            im = im.resize((size, size))
        else:
            im = im.crop((x1, y1, x2, y2)).resize((size, size))
        a = np.asarray(im, np.float32) / 255.0
        return torch.from_numpy(a.transpose(2, 0, 1))  # 3,H,W
    except Exception:
        return torch.zeros(3, size, size)


class TinyCropEncoder(nn.Module):
    def __init__(self, out_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(32, out_dim)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))


class AimResidualAdapter(nn.Module):
    def __init__(self, n_tasks=32, crop_dim=32, task_dim=16, chunk=8, adim=16, clamp=CLAMP):
        super().__init__()
        self.chunk = chunk; self.adim = adim; self.clamp = clamp
        self.crop_enc = TinyCropEncoder(crop_dim)
        self.task_emb = nn.Embedding(max(n_tasks, 1), task_dim)
        in_dim = 5 + crop_dim + task_dim + 16 + chunk * adim
        hid = 192
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, chunk * adim),
        )
        # near-zero init so we start as identity over the base engram
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, box5, crop, tid, state16, base_chunk):
        ce = self.crop_enc(crop)
        te = self.task_emb(tid.clamp(min=0))
        x = torch.cat([box5, ce, te, state16, base_chunk.flatten(1)], dim=1)
        delta = self.mlp(x).view(-1, self.chunk, self.adim)
        return torch.tanh(delta) * self.clamp


def _load_phase0_engram(task: str):
    from unibot.brain.router import _load_ckpt
    tdir = BRAIN_DIR / "tasks" / task
    man = json.loads((tdir / "manifest.json").read_text())
    ph0 = next(p for p in man["phases"] if p["id"] == 0)
    model, stats, meta = _load_ckpt(tdir / ph0["engram_file"])
    uses_vision = bool(ph0.get("uses_vision") or meta.get("use_vision"))
    return model, stats, meta, uses_vision, ph0


@torch.no_grad()
def base_chunk(model, stats, meta, uses_vision, state16_now: np.ndarray, frame_path: Path | None, lang_text: str):
    """Run phase0 engram -> denorm (chunk,16) action."""
    from unibot.muscle_memory import hash_tokens
    vocab = int(meta.get("lang_vocab", 512))
    lang = torch.tensor(hash_tokens(lang_text, vocab, 12), dtype=torch.long)[None]
    s = np.asarray(state16_now, np.float32)[None, :]  # (1,16) treated as history? model expects (B,T,D)
    # proprio history: repeat as 4 frames
    hist = np.repeat(s[:, None, :], 4, axis=1)
    sm, sstd = stats["state_mean"][None, None], stats["state_std"][None, None] + 1e-6
    prop = torch.from_numpy(((hist - sm) / sstd).astype(np.float32))
    frames = None
    if uses_vision and frame_path and frame_path.exists():
        im = Image.open(frame_path).convert("RGB").resize((128, 128))
        a = np.asarray(im, np.float32) / 255.0
        frames = torch.from_numpy(a.transpose(2, 0, 1))[None, None]  # (1,1,3,128,128)
    elif uses_vision:
        frames = torch.zeros(1, 1, 3, 128, 128)
    chunk, conf = model(lang, prop, frames=frames)
    a = chunk[0].numpy()
    a = a * stats["action_std"][None] + stats["action_mean"][None]
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_dataset(task: str, max_samples=0):
    jsonl = GRASP_DIR / f"{task}.jsonl"
    if not jsonl.exists():
        raise FileNotFoundError(jsonl)
    from unibot.challenge_data import data_files, read_split_columns
    root = TASKS_DATA / task
    cols = read_split_columns(data_files(root))
    action = cols["action"].astype(np.float32)  # (N,16)
    state = cols["state"].astype(np.float32)
    ep_idx = cols["episode_index"]
    # episode start offsets
    ep_changes = np.flatnonzero(np.diff(ep_idx)) + 1
    ep_starts = np.concatenate([[0], ep_changes])
    ep_ids = ep_idx[ep_starts]  # may not be 0..k if sparse; map by value
    ep_start_map = {}
    ep_end_map = {}
    for s, e in zip(ep_starts, np.concatenate([ep_changes, [len(ep_idx)]])):
        eid = int(ep_idx[s]); ep_start_map[eid] = int(s); ep_end_map[eid] = int(e)

    model, stats, meta, uses_vision, ph0 = _load_phase0_engram(task)
    lang_text = "Put the top book onto the bookshelf." if "Bookshelf" in task else task
    man = json.loads((BRAIN_DIR / "tasks" / task / "manifest.json").read_text())
    phrases = man.get("phrases") or [lang_text]
    lang_text = phrases[0]

    rows = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
    samples = []
    for r in rows:
        b = pick_box(r.get("boxes", []), task)
        if b is None:
            continue
        ep = int(r["ep"]); row = int(r["row"])
        # global row: grasp_map's ep is the segmenter episode order (0-based over full dataset)
        # map via ep_start_map by ordinal
        ord_eps = sorted(ep_start_map.keys())
        if ep < len(ord_eps):
            g0 = ep_start_map[ord_eps[ep]]
            gend = ep_end_map[ord_eps[ep]]
        else:
            continue
        g = g0 + row
        if g + 8 > gend or g < g0:
            # try absolute if row looks global
            g = row
            if g + 8 > action.shape[0]:
                continue
        demo_chunk = action[g:g + 8]  # (8,16)
        state_now = np.asarray(r.get("state_now", state[g]), np.float32)
        frame_rel = r.get("frame", "")
        # resolve frame path
        fp = GRASP_DIR / frame_rel
        if not fp.exists():
            fp = GRASP_DIR / task / Path(frame_rel).name
        if not fp.exists():
            # try frames/ subdir
            cand = list((GRASP_DIR / task).rglob(Path(frame_rel).name)) if (GRASP_DIR / task).exists() else []
            fp = cand[0] if cand else fp
        base = base_chunk(model, stats, meta, uses_vision, state_now, fp if fp.exists() else None, lang_text)
        resid = np.clip(demo_chunk - base, -CLAMP, CLAMP).astype(np.float32)
        samples.append({
            "box5": box_feat(b, r["img"]),
            "crop": crop_tensor(fp, b),
            "tid": task_id(task),
            "state": state_now.astype(np.float32),
            "base": base.astype(np.float32),
            "resid": resid,
            "ep": ep,
        })
        if max_samples and len(samples) >= max_samples:
            break
    return samples, {"uses_vision": uses_vision, "lang": lang_text, "n": len(samples)}


def train(task: str, epochs=40, batch=32, lr=1e-3, max_samples=0):
    samples, info = build_dataset(task, max_samples=max_samples)
    if len(samples) < 12:
        print(f"too few samples ({len(samples)}) for {task}"); return 2
    # split by episode
    eps = np.array([s["ep"] for s in samples])
    ueps = np.unique(eps)
    val_n = max(2, int(round(len(ueps) * 0.2)))
    val_eps = set(ueps[::max(1, len(ueps)//val_n)][:val_n].tolist())
    tr = [s for s in samples if s["ep"] not in val_eps]
    va = [s for s in samples if s["ep"] in val_eps]
    if len(va) < 2: va = samples[-max(2,len(samples)//5):]; tr = samples[:-len(va)]
    dev = "cpu"
    model = AimResidualAdapter(n_tasks=max(32, len(_task_list()))).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def batches(items, bs, shuffle=True):
        idx = np.arange(len(items))
        if shuffle: np.random.shuffle(idx)
        for i in range(0, len(idx), bs):
            j = idx[i:i+bs]
            yield {k: (torch.stack([items[t][k] for t in j]) if k=="crop" else
                        torch.tensor(np.stack([items[t][k] for t in j])) if k not in ("tid","ep") else
                        torch.tensor([items[t][k] for t in j], dtype=torch.long))
                   for k in ("box5","crop","tid","state","base","resid")}

    def eval_loss(items):
        model.eval(); tot=n=0.0
        with torch.no_grad():
            for b in batches(items, batch, False):
                pred = model(b["box5"].to(dev), b["crop"].to(dev), b["tid"].to(dev), b["state"].to(dev), b["base"].to(dev))
                l = F.l1_loss(pred, b["resid"].to(dev)); tot += l.item()*len(b["tid"]); n += len(b["tid"])
        return tot/max(n,1)

    print(f"{task}: {len(tr)} train / {len(va)} val samples, base_uses_vision={info['uses_vision']}")
    base_mae = float(np.mean([np.abs(s["resid"]) for s in va])) # if pred 0
    print(f"val residual MAE if zero-delta: {base_mae:.5f} rad")
    best = 1e9
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{task}.pt"
    for ep in range(1, epochs+1):
        model.train()
        for b in batches(tr, batch, True):
            pred = model(b["box5"].to(dev), b["crop"].to(dev), b["tid"].to(dev), b["state"].to(dev), b["base"].to(dev))
            loss = F.l1_loss(pred, b["resid"].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        if ep==1 or ep%5==0 or ep==epochs:
            vl = eval_loss(va)
            star = " *" if vl < best else ""
            if vl < best:
                best = vl
                torch.save({"task":task,"state_dict":model.state_dict(),"config":{
                    "n_tasks":max(32,len(_task_list())),"clamp":CLAMP,"chunk":8,"adim":16,
                    "crop_dim":32,"task_dim":16},"val_mae":best,"info":info}, out)
            print(f"epoch {ep:3d}  val_resid_mae={vl:.5f} rad (zero={base_mae:.5f}){star}")
    print(f"saved {out}  best_val_resid_mae={best:.5f}  improvement_vs_zero={(base_mae-best)/max(base_mae,1e-9)*100:+.1f}%")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    tr = sub.add_parser("train")
    tr.add_argument("--task", required=True)
    tr.add_argument("--epochs", type=int, default=40)
    tr.add_argument("--batch", type=int, default=32)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--max-samples", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "train":
        return train(args.task, epochs=args.epochs, batch=args.batch, lr=args.lr, max_samples=args.max_samples)
    ap.print_help(); return 2

if __name__ == "__main__":
    raise SystemExit(main())

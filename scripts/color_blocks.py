#!/usr/bin/env python3
"""Color-block locator for live monitoring (HSV segmentation, numpy only).

Reads RGB camera frames (the 128x128 cam_left_high the model sees) and
segments vivid red / yellow / green blocks, reporting each blob's centroid
(normalized x: 0=left, 1=right), area and mean RGB. Used by the monitoring
agent to score block placement against the ColorArrangement rubric
(red=rightmost, green=middle, yellow=leftmost).

    .venv/bin/python scripts/color_blocks.py <frame.png> [more.png ...]
    .venv/bin/python scripts/color_blocks.py --dir <frames_dir> --last 3
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from collections import deque

import numpy as np
from PIL import Image


def hsv(arr):
    a = arr.astype(np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(-1); mn = a.min(-1); d = mx - mn
    h = np.zeros_like(mx)
    m = (d != 0) & (mx == r)
    h[m] = ((g[m] - b[m]) / d[m]) % 6
    m = (d != 0) & (mx == g)
    h[m] = ((b[m] - r[m]) / d[m]) + 2
    m = (d != 0) & (mx == b)
    h[m] = ((r[m] - g[m]) / d[m]) + 4
    h = (h / 6.0) % 1.0
    s = np.where(mx == 0, 0.0, d / (mx + 1e-8))
    return h, s, mx


def masks(arr):
    h, s, v = hsv(arr)
    h6 = h * 6.0
    vivid = (s > 0.45) & (v > 0.30)
    red = vivid & ((h6 < 0.55) | (h6 >= 5.4))
    # the "yellow" block renders orange-yellow in RGB (hue ~0.6-2.35 in h6 terms)
    yellow = vivid & (h6 >= 0.55) & (h6 < 2.35)
    green = vivid & (h6 >= 2.35) & (h6 < 3.7)
    return {"red": red, "yellow": yellow, "green": green}


def blobs(mask, arr, min_area=6):
    H, W = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    out = []
    for y in range(H):
        for x in range(W):
            if not mask[y, x] or seen[y, x]:
                continue
            q = deque([(y, x)]); seen[y, x] = True
            pts = []
            while q:
                cy, cx = q.popleft(); pts.append((cy, cx))
                for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1),
                               (cy + 1, cx + 1), (cy - 1, cx - 1), (cy + 1, cx - 1), (cy - 1, cx + 1)):
                    if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True; q.append((ny, nx))
            if len(pts) >= min_area:
                ys = [p[0] for p in pts]; xs = [p[1] for p in pts]
                mean_rgb = arr[ys, xs].reshape(-1, 3).mean(0).round().astype(int).tolist()
                out.append({
                    "cx": round(float(np.mean(xs)) / W, 3),
                    "cy": round(float(np.mean(ys)) / H, 3),
                    "w": max(xs) - min(xs) + 1,
                    "h": max(ys) - min(ys) + 1,
                    "area": len(pts),
                    "mean_rgb": mean_rgb,
                    "bbox": [min(xs), min(ys), max(xs), max(ys)],
                })
    out.sort(key=lambda b: b["cx"])
    return out


def locate(path_or_arr, min_area=6):
    if isinstance(path_or_arr, str):
        arr = np.asarray(Image.open(path_or_arr).convert("RGB"))
    else:
        arr = path_or_arr
    ms = masks(arr)
    return {c: blobs(m, arr, min_area) for c, m in ms.items()}


def format_summary(res):
    parts = []
    for c in ("red", "yellow", "green"):
        bs = res.get(c, [])
        if not bs:
            parts.append(f"{c}: none")
        else:
            parts.append(f"{c}: " + " ".join(f"x={b['cx']:.2f},y={b['cy']:.2f},area={b['area']}" for b in bs[:3]))
    return " | ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*")
    ap.add_argument("--dir", default=None)
    ap.add_argument("--last", type=int, default=1)
    ap.add_argument("--min-area", type=int, default=6)
    args = ap.parse_args()
    paths = list(args.images)
    if args.dir:
        fs = sorted(glob.glob(os.path.join(args.dir, "t*.png")), key=lambda p: int("".join(ch for ch in os.path.basename(p) if ch.isdigit()) or 0))
        paths += fs[-args.last:]
    for p in paths:
        res = locate(p, args.min_area)
        print(os.path.basename(p))
        for c in ("red", "yellow", "green"):
            for b in res[c]:
                print(f"  {c:6s} cx={b['cx']:.2f} cy={b['cy']:.2f} area={b['area']:3d} rgb={b['mean_rgb']} bbox={b['bbox']}")
        print("  summary:", format_summary(res))


if __name__ == "__main__":
    main()

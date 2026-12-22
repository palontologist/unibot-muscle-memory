"""Cheap visual attribute extraction for tracked objects."""
from __future__ import annotations

import numpy as np


def _clip_bbox(bbox, W, H):
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1 = max(0, min(W - 1, x1)); x2 = max(0, min(W, x2))
    y1 = max(0, min(H - 1, y1)); y2 = max(0, min(H, y2))
    if x2 <= x1: x2 = min(W, x1 + 1)
    if y2 <= y1: y2 = min(H, y1 + 1)
    return x1, y1, x2, y2


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    # rgb float 0..1 or uint8
    a = rgb.astype(np.float32)
    if a.max() > 1.0:
        a = a / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = np.max(a, axis=-1)
    mn = np.min(a, axis=-1)
    diff = mx - mn
    h = np.zeros_like(mx)
    mask = diff != 0
    idx = (mx == r) & mask
    h[idx] = ((g[idx] - b[idx]) / diff[idx]) % 6
    idx = (mx == g) & mask
    h[idx] = ((b[idx] - r[idx]) / diff[idx]) + 2
    idx = (mx == b) & mask
    h[idx] = ((r[idx] - g[idx]) / diff[idx]) + 4
    h = (h / 6.0) % 1.0
    s = np.where(mx == 0, 0.0, diff / (mx + 1e-8))
    v = mx
    return np.stack([h, s, v], axis=-1)


def color_name(hsv_mean: np.ndarray) -> str:
    h, s, v = float(hsv_mean[0]), float(hsv_mean[1]), float(hsv_mean[2])
    if v < 0.2:
        return "black"
    if s < 0.18 and v > 0.8:
        return "white"
    if s < 0.2:
        return "gray"
    h6 = h * 6.0
    if h6 < 0.5 or h6 >= 5.5:
        return "red"
    if h6 < 1.5:
        return "orange" if v > 0.45 else "brown"
    if h6 < 2.2:
        return "yellow"
    if h6 < 3.5:
        return "green"
    if h6 < 4.5:
        return "blue"
    return "purple"


def brown_score(hsv_mean: np.ndarray) -> float:
    h, s, v = float(hsv_mean[0]), float(hsv_mean[1]), float(hsv_mean[2])
    # brown: orange-ish hue, moderate saturation, not too bright/dark
    h6 = h * 6.0
    hue_ok = 1.0 - min(1.0, abs(h6 - 0.8) / 1.2)  # peak near orange/brown
    sat_ok = 1.0 - min(1.0, abs(s - 0.55) / 0.55)
    val_ok = 1.0 - min(1.0, abs(v - 0.45) / 0.45)
    return float(max(0.0, min(1.0, 0.45 * hue_ok + 0.30 * sat_ok + 0.25 * val_ok)))


def extract_attrs(rgb: np.ndarray, bbox: list[float], prev_uv: list[float] | None = None) -> dict:
    H, W = rgb.shape[:2]
    x1, y1, x2, y2 = _clip_bbox(bbox, W, H)
    crop = rgb[y1:y2, x1:x2]
    if crop.size == 0:
        crop = rgb[0:1, 0:1]
    hsv = rgb_to_hsv(crop)
    mean = hsv.reshape(-1, 3).mean(axis=0)
    cx = ((x1 + x2) / 2) / max(W, 1)
    cy = ((y1 + y2) / 2) / max(H, 1)
    area = float(((x2 - x1) * (y2 - y1)) / max(W * H, 1))
    motion = 0.0
    if prev_uv is not None:
        motion = float(np.sqrt((cx - prev_uv[0]) ** 2 + (cy - prev_uv[1]) ** 2))
    attrs = {
        "uv": [float(cx), float(cy)],
        "area": area,
        "motion": motion,
        "hsv_mean": [float(mean[0]), float(mean[1]), float(mean[2])],
        "color_name": color_name(mean),
        "brown_score": brown_score(mean),
    }
    return attrs

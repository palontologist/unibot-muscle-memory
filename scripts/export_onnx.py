#!/usr/bin/env python3
"""Export a MuscleMemoryPolicy checkpoint to ONNX and verify with onnxruntime.

    .venv/bin/python scripts/export_onnx.py \
        artifacts/unibot/brain/tasks/G1_Dex1_ColorArrangement/phase0_approach.pt \
        /tmp/color_phase0.onnx

Outputs a single ONNX graph with:
    inputs : lang_ids int64 [B, 12], proprio float32 [B, 4, 16],
             frames float32 [B, num_cameras, 3, S, S]   (only for vision models)
    outputs: chunk float32 [B, T, 16], confidence float32 [B, 1]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch


def load_model(path):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    from unibot.muscle_memory import MuscleMemoryPolicy
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    keys = ("state_dim", "action_dim", "action_chunk_size", "proprio_horizon",
            "lang_vocab", "lang_max_tokens", "embed_dim", "num_heads", "num_loops",
            "use_vision", "num_cameras", "image_size", "patch_size")
    model = MuscleMemoryPolicy(**{k: cfg[k] for k in keys if k in cfg})
    sd = ck["model"]
    if cfg.get("half_saved"):
        sd = {k: v.float() for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, cfg, ck.get("stats", {})


def export_onnx(model, cfg, out_path: Path, opset: int = 17):
    B = 1
    lang_max = int(cfg.get("lang_max_tokens", 12))
    horizon = int(cfg.get("proprio_horizon", 4))
    state_dim = int(cfg.get("state_dim", 16))
    lang = torch.zeros((B, lang_max), dtype=torch.long)
    prop = torch.zeros((B, horizon, state_dim), dtype=torch.float32)
    inputs = (lang, prop)
    input_names = ["lang_ids", "proprio"]
    dynamic_axes = {"lang_ids": {0: "B"}, "proprio": {0: "B"}, "chunk": {0: "B"}, "confidence": {0: "B"}}
    if cfg.get("use_vision"):
        nc = int(cfg.get("num_cameras", 1))
        S = int(cfg.get("image_size", 128))
        frames = torch.zeros((B, nc, 3, S, S), dtype=torch.float32)
        inputs = (lang, prop, frames)
        input_names.append("frames")
        dynamic_axes["frames"] = {0: "B"}

    torch.onnx.export(
        model,
        inputs,
        str(out_path),
        input_names=input_names,
        output_names=["chunk", "confidence"],
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
    )
    return {"input_names": input_names, "output_names": ["chunk", "confidence"]}


def verify(model, cfg, onnx_path: Path, n_bench: int = 50):
    import onnxruntime as ort
    rng = np.random.default_rng(0)
    B = 2
    lang_np = rng.integers(0, int(cfg.get("lang_vocab", 4096)) + 1, size=(B, int(cfg.get("lang_max_tokens", 12)))).astype(np.int64)
    prop_np = rng.standard_normal((B, int(cfg.get("proprio_horizon", 4)), int(cfg.get("state_dim", 16)))).astype(np.float32)
    feeds = {"lang_ids": lang_np, "proprio": prop_np}
    t_args = [torch.from_numpy(lang_np), torch.from_numpy(prop_np)]
    if cfg.get("use_vision"):
        nc = int(cfg.get("num_cameras", 1)); S = int(cfg.get("image_size", 128))
        frames_np = rng.random((B, nc, 3, S, S)).astype(np.float32)
        feeds["frames"] = frames_np
        t_args.append(torch.from_numpy(frames_np))
    with torch.no_grad():
        ref_chunk, ref_conf = model(*t_args)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outs = sess.run(None, feeds)
    max_diff = float(np.max(np.abs(outs[0] - ref_chunk.numpy())))
    conf_diff = float(np.max(np.abs(outs[1] - ref_conf.numpy())))

    # single-sample latency benchmark
    feeds1 = {k: v[:1] for k, v in feeds.items()}
    for _ in range(5):
        sess.run(None, feeds1)
    t0 = time.perf_counter()
    for _ in range(n_bench):
        sess.run(None, feeds1)
    ort_ms = (time.perf_counter() - t0) * 1000 / n_bench
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(n_bench):
            model(*[a[:1] for a in t_args])
        torch_ms = (time.perf_counter() - t0) * 1000 / n_bench
    return {
        "max_abs_diff_chunk": max_diff, "max_abs_diff_confidence": conf_diff,
        "onnxruntime_ms": round(ort_ms, 3), "torch_ms": round(torch_ms, 3),
        "onnx_size_kb": round(onnx_path.stat().st_size / 1024, 1),
        "params": int(model.count_params()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("output")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    model, cfg, _stats = load_model(args.checkpoint)
    out = Path(args.output)
    info = export_onnx(model, cfg, out, args.opset)
    metrics = verify(model, cfg, out)
    print("exported", out, "| input_names:", info["input_names"], "| vision:", bool(cfg.get("use_vision")))
    print("metrics:", metrics)


if __name__ == "__main__":
    main()

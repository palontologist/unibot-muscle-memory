#!/usr/bin/env python3
"""Persist the ColorArrangement live-test capture for offline analysis.

Continuously copies every new camera frame the model sees (and the flight
records / filmstrips / live video) into a stable archive folder so nothing is
lost even if the flight dirs are cleaned later:

    artifacts/unibot/captures/<tag>/
      frames/cam_left_high/tNNNNN.png   # exact 128x128 frames the model got
      sheets/                           # timestamped filmstrip sheets
      flight_records/                   # flushed episode jsonl (+ frames paths)
      video/episode.mp4                 # final video (8 fps, upscaled 384px)
      manifest.md                       # paths + summary

Usage:
  .venv/bin/python scripts/archive_capture.py --task G1_Dex1_ColorArrangement \
      --tag 20261222_color_arrangement --port 8765
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLIGHTS = ROOT / "artifacts" / "unibot" / "brain" / "flights"
LOGS = ROOT / "artifacts" / "unibot" / "logs"
CAP = LOGS / "live_capture"


def find_frames(task, since):
    best = None
    for d in glob.glob(str(FLIGHTS / task / "*-frames")):
        cam = os.path.join(d, "cam_left_high")
        if os.path.isdir(cam) and os.path.getmtime(cam) >= since - 2:
            mt = os.path.getmtime(cam)
            if best is None or mt > best[0]:
                best = (mt, cam)
    return best[1] if best else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="G1_Dex1_ColorArrangement")
    ap.add_argument("--tag", default="20261222_color_arrangement")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--since", type=float, default=None)
    args = ap.parse_args()

    dest = ROOT / "artifacts" / "unibot" / "captures" / args.tag
    fdir = dest / "frames" / "cam_left_high"
    sdir = dest / "sheets"
    rdir = dest / "flight_records"
    vdir = dest / "video"
    for d in (fdir, sdir, rdir, vdir):
        d.mkdir(parents=True, exist_ok=True)

    since = args.since or time.time() - 5
    serve_log = LOGS / f"serve_brain-{args.port}.log"
    log_off = serve_log.stat().st_size if serve_log.exists() else 0
    copied = 0
    last_sheet = 0.0
    last_vid = 0.0
    last_new = time.time()
    seen_records = set()
    cam_dir = None
    print(f"[archive] -> {dest}", flush=True)

    while True:
        try:
            new_cam = find_frames(args.task, since)
            if new_cam and new_cam != cam_dir:
                cam_dir = new_cam
                since = time.time() - 5
                print(f"[archive] watching frames dir: {cam_dir}", flush=True)
            if cam_dir:
                for src in sorted(glob.glob(os.path.join(cam_dir, "t*.png"))):
                    p = fdir / os.path.basename(src)
                    if not p.exists():
                        shutil.copy2(src, p)
                        copied += 1
                        last_new = time.time()

                # filmstrip snapshots every 10s
                if time.time() - last_sheet >= 10 and (CAP / "sheet_latest.png").exists():
                    last_sheet = time.time()
                    try:
                        shutil.copy2(CAP / "sheet_latest.png", sdir / f"sheet_{time.strftime('%H%M%S')}.png")
                    except OSError:
                        pass

                # live mp4 every 15s
                if copied >= 2 and time.time() - last_vid >= 15:
                    last_vid = time.time()
                    try:
                        subprocess.run(
                            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", "8",
                             "-start_number", "0", "-i", str(fdir / "t%05d.png"),
                             "-vf", "scale=384:384:flags=neighbor", "-c:v", "libx264",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                             str(vdir / "episode.mp4")],
                            check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            timeout=30,
                        )
                    except Exception:
                        pass

            # flight records (flushed on reset/disconnect)
            for rec in glob.glob(str(FLIGHTS / args.task / "*.jsonl")):
                if os.path.getmtime(rec) >= since - 2 and rec not in seen_records:
                    seen_records.add(rec)
                    shutil.copy2(rec, rdir / os.path.basename(rec))
                    print(f"[archive] flight record copied: {os.path.basename(rec)}", flush=True)

            # detect disconnect to finalize
            if serve_log.exists():
                size = serve_log.stat().st_size
                if size > log_off:
                    with open(serve_log, "r", errors="replace") as fh:
                        fh.seek(log_off)
                        txt = fh.read()
                    log_off = size
                    if "disconnected" in txt:
                        time.sleep(2)
                        # final copies + final mp4
                        for src in glob.glob(os.path.join(cam_dir or "", "t*.png")):
                            p = fdir / os.path.basename(src)
                            if not p.exists():
                                shutil.copy2(src, p)
                        for rec in glob.glob(str(FLIGHTS / args.task / "*.jsonl")):
                            if rec not in seen_records:
                                seen_records.add(rec)
                                shutil.copy2(rec, rdir / os.path.basename(rec))
                        if copied >= 2:
                            try:
                                subprocess.run(
                                    ["ffmpeg", "-y", "-loglevel", "error", "-framerate", "8",
                                     "-start_number", "0", "-i", str(fdir / "t%05d.png"),
                                     "-vf", "scale=384:384:flags=neighbor", "-c:v", "libx264",
                                     "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                     str(vdir / "episode.mp4")],
                                    check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    timeout=60,
                                )
                            except Exception:
                                pass
                        print(f"[archive] disconnect seen — finalized {copied} frames", flush=True)
                        break
            time.sleep(1)
        except KeyboardInterrupt:
            break
        except Exception as e:  # noqa: BLE001
            print(f"[archive] error: {e}", flush=True)
            time.sleep(2)

    # manifest
    lines = [
        f"# Capture {args.tag}",
        f"- task: {args.task}",
        f"- source frames dir: {cam_dir}",
        f"- frames saved: {copied}",
        f"- flight records: {[p.name for p in sorted(rdir.glob('*.jsonl'))]}",
        f"- video: {vdir / 'episode.mp4'}",
        f"- sheets: {len(list(sdir.glob('*.png')))} files",
        "",
        "## Layout",
        "- frames/cam_left_high/tNNNNN.png = exact 128x128 RGB frames the model received (cam_left_high)",
        "- sheets/ = annotated filmstrips over time",
        "- flight_records/*.jsonl = per-step brain log: phase, sign, gripper cmd/meas, widths, conf, model, action a0, state s16, subgoals",
        "- video/episode.mp4 = 8 fps video of the episode frames",
        "",
        "## Analysis helpers",
        "- scripts/color_blocks.py --dir <frames> --last N  (HSV red/yellow/green block x,y positions)",
        "- scripts/analyze_flights.py  (flight summaries)",
    ]
    (dest / "manifest.md").write_text("\n".join(lines) + "\n")
    print(f"[archive] done: {copied} frames in {fdir}", flush=True)


if __name__ == "__main__":
    main()

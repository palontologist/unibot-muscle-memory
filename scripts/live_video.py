#!/usr/bin/env python3
"""Live video wall + frame capture for a single-task test (default ColorArrangement).

The BrainRouter flight recorder writes the exact camera frame the model sees
(`cam_left_high`) to disk on every step. This process:
  * watches the newest episode frames dir under
    artifacts/unibot/brain/flights/<task>/*-frames/cam_left_high/
  * writes annotated snapshots the monitoring agent can inspect:
      artifacts/unibot/logs/live_capture/sheet_latest.png   (filmstrip of recent frames)
      artifacts/unibot/logs/live_capture/frame_latest.png   (current frame, upscaled)
      artifacts/unibot/logs/live_capture/archive/...        (timestamped filmstrips)
  * renders a live MP4 of the episode frames seen so far (ffmpeg, 8 fps)
  * serves an auto-refreshing HTML page:  http://127.0.0.1:8089/

Usage:
  .venv/bin/python scripts/live_video.py [--task G1_Dex1_ColorArrangement] [--port 8089]
"""
from __future__ import annotations

import argparse
import glob
import io
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
FLIGHTS = ROOT / "artifacts" / "unibot" / "brain" / "flights"
LOGS = ROOT / "artifacts" / "unibot" / "logs"
CAP = LOGS / "live_capture"
ARCH = CAP / "archive"
SERVE_LOG = LOGS / "serve_brain-8765.log"
STARTED = time.time()

STATE = {
    "task": "G1_Dex1_ColorArrangement",
    "port": 8765,
    "frames_dir": None,
    "n_frames": 0,
    "sheet": None,
    "frame": None,
    "video": None,
    "status": {},
    "updated": 0.0,
}


def latest_status():
    """Latest step line / scoring from serve log."""
    out = {}
    try:
        with open(SERVE_LOG, "rb") as fh:
            fh.seek(max(0, os.path.getsize(SERVE_LOG) - 65536))
            txt = fh.read().decode(errors="replace")
        for line in txt.splitlines():
            m = re.search(
                r"step=(\d+) task=(\S+) phase=(\S+) sign=(\S+) model=(\S+) "
                r"conf=(\S+) vision=(\S+) lw=(\S+) rw=(\S+) hold=(\S+) pts=(\S+) "
                r"move=(\S+) lcmd=(\S+) rcmd=(\S+) stages=\[(.*)\]",
                line,
            )
            if m:
                out = {
                    "step": int(m.group(1)), "task": m.group(2), "phase": m.group(3),
                    "sign": m.group(4), "model": m.group(5), "conf": m.group(6),
                    "vision": m.group(7), "lw": m.group(8), "rw": m.group(9),
                    "hold": m.group(10), "pts": m.group(11), "move": m.group(12),
                    "lcmd": m.group(13), "rcmd": m.group(14), "stages": m.group(15),
                    "time": line.split()[0] + " " + line.split()[1],
                }
            if "client" in line and "connected" in line:
                out["last_conn"] = line.strip()
            if "flight summary" in line:
                out["last_flight"] = line.split("]")[-1].strip()[:300]
    except Exception:
        pass
    return out


def find_frames(task):
    """Newest frames dir for THIS run only (ignore old episodes from earlier tests)."""
    cands = glob.glob(str(FLIGHTS / task / "*-frames"))
    best = None
    for d in cands:
        cam = os.path.join(d, "cam_left_high")
        if os.path.isdir(cam):
            mt = max(os.path.getmtime(d), os.path.getmtime(cam))
            if mt < STARTED - 2:
                continue
            if best is None or mt > best[0]:
                best = (mt, cam)
    return best[1] if best else None


def sheet_from_frames(frames, n=12, cols=4, tile=256, title=""):
    sel = frames
    if len(frames) > n:
        idx = sorted(set(round(i * (len(frames) - 1) / (n - 1)) for i in range(n)))
        sel = [frames[i] for i in idx]
    rows = (len(sel) + cols - 1) // cols
    head = 28
    W, H = cols * tile, rows * (tile + 20) + head
    sheet = Image.new("RGB", (W, H), (12, 12, 14))
    d = ImageDraw.Draw(sheet)
    d.text((6, 6), title[:120], fill=(230, 230, 230))
    for k, (i, p) in enumerate(zip(
        sorted(set(round(i * (len(frames) - 1) / (n - 1)) for i in range(n))) if len(frames) > n else range(len(frames)),
        sel,
    )):
        try:
            im = Image.open(p).convert("RGB").resize((tile, tile), Image.BICUBIC)
        except Exception:
            continue
        x = (k % cols) * tile
        y = head + (k // cols) * (tile + 20)
        sheet.paste(im, (x, y + 18))
        d.text((x + 4, y + 3), f"frame {i}", fill=(255, 190, 90))
    return sheet


def frame_name_num(p):
    m = re.search(r"t(\d+)\.png$", os.path.basename(p))
    return int(m.group(1)) if m else 0


def updater(task, interval):
    last_sig = None
    last_arch = 0.0
    last_vid = 0.0
    while True:
        try:
            cam = find_frames(task)
            STATE["status"] = latest_status()
            if not cam:
                STATE["frames_dir"] = None
                STATE["n_frames"] = 0
                time.sleep(interval)
                continue
            if cam:
                files = sorted(glob.glob(os.path.join(cam, "t*.png")), key=frame_name_num)
                if files:
                    n = len(files)
                    STATE["frames_dir"] = cam
                    STATE["n_frames"] = n
                    sig = (cam, n, files[-1])
                    st = STATE["status"]
                    title = (
                        f"{task.replace('G1_Dex1_', '')} | frames seen by model: {n} | "
                        f"step {st.get('step', '?')} phase {st.get('phase', '?')} "
                        f"{st.get('sign', '')} conf {st.get('conf', '?')} "
                        f"pts {st.get('pts', '?')} move {st.get('move', '?')}"
                    )
                    if sig != last_sig:
                        last_sig = sig
                        latest = Image.open(files[-1]).convert("RGB")
                        big = latest.resize((latest.width * 3, latest.height * 3), Image.NEAREST)
                        big.save(CAP / "frame_latest.png")
                        sheet = sheet_from_frames(files, title=title)
                        sheet.save(CAP / "sheet_latest.png")
                        STATE["sheet"] = str(CAP / "sheet_latest.png")
                        STATE["frame"] = str(CAP / "frame_latest.png")
                        STATE["updated"] = time.time()
                    # periodic archive copy
                    if time.time() - last_arch > 10:
                        last_arch = time.time()
                        try:
                            (CAP / "sheet_latest.png").read_bytes()
                            io.open(ARCH / f"{task}_sheet_{time.strftime('%H%M%S')}.png", "wb").write((CAP / "sheet_latest.png").read_bytes())
                        except Exception:
                            pass
                    # live mp4 (frames so far); rebuilt at most every 5s
                    if n >= 2 and time.time() - last_vid > 5:
                        last_vid = time.time()
                        out = CAP / f"{task}_live.mp4"
                        try:
                            subprocess.run(
                                ["ffmpeg", "-y", "-loglevel", "error", "-framerate", "8",
                                 "-start_number", "0", "-i", os.path.join(cam, "t%05d.png"),
                                 "-vf", "scale=384:384:flags=neighbor", "-c:v", "libx264",
                                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                                check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20,
                            )
                            STATE["video"] = str(out)
                        except Exception:
                            pass
        except Exception as e:  # noqa: BLE001
            print("[live_video] updater error:", e, flush=True)
        time.sleep(interval)


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="2"><title>ColorArrangement live</title>
<style>body{background:#0b0b0d;color:#eee;font-family:monospace;margin:16px}
img{max-width:100%;border:1px solid #333;border-radius:8px}
.row{display:flex;gap:16px;flex-wrap:wrap}.card{flex:1 1 420px}
h1{font-size:16px;color:#ffb45e}small{color:#888}</style></head><body>
<h1>__TITLE__</h1>
<div class="row">
<div class="card"><h3>Model camera (latest frame it sees)</h3>
<img src="/frame.png?t=__TS__" width="384"></div>
<div class="card"><h3>Filmstrip (episode frames)</h3>
<img src="/sheet.png?t=__TS__"></div>
</div>
<p><a style="color:#7fd" href="/video.mp4?t=__TS__">download current live mp4</a> · <a style="color:#7fd" href="/status.txt?t=__TS__">status</a> · <small>refresh 2s · __TIME__</small></p>
<p><small>__STATUS__</small></p>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype="text/html"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        task = STATE["task"]
        if path in ("/", "/index.html"):
            st = STATE["status"]
            title = f"{task.replace('G1_Dex1_', '')} live — {time.strftime('%H:%M:%S')}"
            body = (PAGE.replace("__TITLE__", title)
                    .replace("__TS__", str(time.time()))
                    .replace("__TIME__", time.strftime("%Y-%m-%d %H:%M:%S"))
                    .replace("__STATUS__", str(st)[:500])).encode()
            self._send(200, body)
        elif path == "/frame.png":
            p = Path(STATE["frame"] or (CAP / "frame_latest.png"))
            self._send(200, p.read_bytes() if p.exists() else b"", "image/png")
        elif path == "/sheet.png":
            p = Path(STATE["sheet"] or (CAP / "sheet_latest.png"))
            self._send(200, p.read_bytes() if p.exists() else b"", "image/png")
        elif path == "/video.mp4":
            p = Path(STATE["video"] or (CAP / f"{task}_live.mp4"))
            self._send(200, p.read_bytes() if p.exists() else b"", "video/mp4")
        elif path == "/status.txt":
            txt = f"frames_dir={STATE['frames_dir']}\nn_frames={STATE['n_frames']}\nupdated={STATE['updated']}\nstatus={STATE['status']}\n"
            self._send(200, txt.encode(), "text/plain")
        else:
            self._send(404, b"not found", "text/plain")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="G1_Dex1_ColorArrangement")
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--interval", type=float, default=1.0)
    args = ap.parse_args()
    CAP.mkdir(parents=True, exist_ok=True)
    ARCH.mkdir(parents=True, exist_ok=True)
    for stale in list(CAP.glob("*.png")) + list(CAP.glob("*.mp4")) + list(ARCH.glob("*")):
        try:
            stale.unlink()
        except OSError:
            pass
    threading.Thread(target=updater, args=(args.task, args.interval), daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"live video wall: http://127.0.0.1:{args.port}/  (task {args.task})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

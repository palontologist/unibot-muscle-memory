#!/usr/bin/env python
"""Live flight-viewer: watch every robot's camera + brain state in a browser.

Scans artifacts/unibot/brain/flights/ for the newest in-progress/completed
episode per task, and maps tasks to robot ports via the serve_brain logs, so
each card shows: robot port, task, step count, phase/sign (from the live log),
and the latest camera frame the brain actually received.

    python scripts/live_view.py [port]     # default http://127.0.0.1:8088

Refreshes every 3 s. No dependencies beyond stdlib.
"""

import glob
import html
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLIGHTS = os.path.join(ROOT, "artifacts", "unibot", "brain", "flights")
LOGS = os.path.join(ROOT, "artifacts", "unibot", "logs")
MAX_AGE_MIN = float(os.environ.get("LIVE_VIEW_MAX_AGE_MIN", "10"))


def _fresh(path):
    """True when path was touched within MAX_AGE_MIN minutes (ignores stale runs)."""
    try:
        return (time.time() - os.path.getmtime(path)) <= MAX_AGE_MIN * 60
    except OSError:
        return False


def port_status():
    """port -> (task, phase, sign, step, model) from the latest log line.

    Stale logs from previous runs (ports 8766-8772 from Nov 5 etc.) are ignored;
    only logs active within MAX_AGE_MIN minutes are shown.
    """
    out = {}
    for port in range(8765, 8773):
        p = os.path.join(LOGS, f"serve_brain-{port}.log")
        if not os.path.exists(p) or not _fresh(p):
            continue
        task = phase = sign = step = model = None
        with open(p, "rb") as f:
            f.seek(max(0, os.path.getsize(p) - 8192))
            for line in f.read().decode(errors="replace").splitlines():
                m = re.search(r"step=(\d+) task=(\S+) phase=(\S+) sign=(\S+) model=(\S+)", line)
                if m:
                    step, task, phase, sign, model = m.groups()
        out[port] = (task, phase, sign, step, model)
    return out


def newest_frames(task):
    dirs = glob.glob(os.path.join(FLIGHTS, task, "*-frames"))
    dirs = [d for d in dirs if _fresh(d)]
    if not dirs:
        return None, 0
    latest = max(dirs, key=os.path.getmtime)
    cam = os.path.join(latest, "cam_left_high")
    pngs = sorted(glob.glob(os.path.join(cam, "t*.png")))
    return (cam, len(pngs)) if pngs else (None, 0)


def page():
    statuses = port_status()
    cards = []
    for port, (task, phase, sign, step, model) in sorted(statuses.items()):
        if not task or task == "None":
            continue
        cam, n = newest_frames(task)
        img = (f'<img src="/img?task={html.escape(task)}" '
               'style="width:100%;image-rendering:pixelated">' if cam else
               '<div style="color:#888;padding:30px;text-align:center">no frames yet</div>')
        cards.append(f"""
        <div style="border:1px solid #333;border-radius:10px;padding:10px;background:#111">
          <div style="font-weight:bold;color:#7fd">port {port} — {html.escape(task.replace('G1_Dex1_',''))}</div>
          <div style="color:#fb5;font-size:13px">phase {phase or '?'} · {html.escape(sign or '')} · step {step or '?'} · frames {n}</div>
          {img}
          <div style="color:#888;font-size:11px">{html.escape(model or '')}</div>
        </div>""")
    body = "".join(cards) or "<h3>Waiting for evaluator connection on port 8765 (single-task test: ColorArrangement).</h3>"
    return f"""<!doctype html><meta http-equiv="refresh" content="3">
    <title>UniBot live flight view</title>
    <body style="background:#000;color:#eee;font-family:monospace;margin:20px">
    <h2>🤖 Brain live view — each robot's camera feed as the model sees it (128×128, ~5 fps)</h2>
    <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px">{body}</div>
    """


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/img":
            task = parse_qs(u.query).get("task", [""])[0]
            cam, n = newest_frames(os.path.basename(task))
            if cam and n:
                path = os.path.join(cam, f"t{n - 1:05d}.png")
                try:
                    data = open(path, "rb").read()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                except OSError:
                    pass
            self.send_response(404)
            self.end_headers()
            return
        data = page().encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8088
    print(f"live viewer: http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()

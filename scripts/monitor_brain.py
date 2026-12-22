#!/usr/bin/env python3
"""Live monitor for a BrainRouter test session.

Tails the serve_brain log (live step/phase/sign lines + flushed flight
summaries) and watches artifacts/unibot/brain/flights/ for newly written
episode files, printing model-performance metrics for each episode.

    .venv/bin/python scripts/monitor_brain.py [port] [--heartbeat 30]

Output goes to stdout; run under nohup/tee to keep a file:
    nohup .venv/bin/python scripts/monitor_brain.py 8765 \
        > artifacts/unibot/logs/monitor-8765-$(date -u +%Y%m%d).log 2>&1 &
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "artifacts" / "unibot" / "logs"
FLIGHTS = ROOT / "artifacts" / "unibot" / "brain" / "flights"


def summarize_flight(path: Path) -> str:
    try:
        with open(path) as fh:
            header = json.loads(fh.readline())
            rows = [json.loads(line) for line in fh if line.strip()]
        if not rows:
            return f"{path.name}: empty"
        phases = [int(r.get("ph", 0)) for r in rows]
        runs = []
        for i, p in enumerate(phases):
            if not runs or runs[-1][0] != p:
                runs.append([p, i])
        signs = Counter(r.get("sign") for r in rows)
        confs = [float(r.get("conf") or 0.0) for r in rows]
        itv = sum(1 for r in rows if r.get("itv"))
        moves = []
        prev = None
        for r in rows:
            a = r.get("a0")
            if a and prev is not None:
                moves.append(sum(abs(x - y) for x, y in zip(a[:14], prev[:14])) / 14.0)
            prev = a
        avg_move = sum(moves) / len(moves) if moves else 0.0
        sg = rows[-1].get("subgoals") or {}
        lines = [
            f"EPISODE {header.get('task')} | file={path.name}",
            f"  steps={len(rows)} max_phase={max(phases)} duration_ms={rows[-1].get('ms')}",
            f"  holds={signs.get('CONTACT_VERIFIED', 0)} releases={signs.get('PLACE_AND_RELEASE', 0)} "
            f"recoveries={signs.get('RECOVERY_REOPEN', 0)} interventions={itv}",
            f"  phase_runs={runs}",
            f"  conf mean={sum(confs)/len(confs):.2f} last={confs[-1]:.2f} | avg_arm_delta={avg_move:.4f} rad/step",
            f"  subgoals={sg.get('achieved_points')}/{sg.get('total_points')} "
            f"stages={[(s.get('id'), s.get('status')) for s in (sg.get('stages') or [])]}",
            f"  models={sorted(set(r.get('model') for r in rows))}",
        ]
        return "\n".join(lines)
    except Exception as e:  # noqa: BLE001
        return f"{path.name}: summary failed: {e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("port", nargs="?", type=int, default=8765)
    ap.add_argument("--heartbeat", type=int, default=30)
    args = ap.parse_args()

    log_path = LOGS / f"serve_brain-{args.port}.log"
    print(f"[monitor] watching {log_path}", flush=True)
    for _ in range(100):
        if log_path.exists():
            break
        time.sleep(0.1)

    url_file = LOGS / f"tunnel_url_{args.port}.txt"
    seen = set(glob.glob(str(FLIGHTS / "*" / "*.jsonl")))
    offset = 0
    last_hb = time.time()
    last_line = "no activity yet"
    last_url = None
    while True:
        try:
            size = log_path.stat().st_size
            if size < offset:
                offset = 0
            with open(log_path, "r", errors="replace") as fh:
                fh.seek(offset)
                chunk = fh.read()
                offset = fh.tell()
            for line in chunk.splitlines():
                print(line, flush=True)
                if "step=" in line:
                    last_line = line.strip()
                elif "server listening" in line:
                    last_line = line.strip()
            for p in glob.glob(str(FLIGHTS / "*" / "*.jsonl")):
                if p not in seen:
                    seen.add(p)
                    print(summarize_flight(Path(p)), flush=True)
            if url_file.exists():
                url = url_file.read_text().strip()
                if url != last_url:
                    if last_url is not None:
                        print(f"[monitor {time.strftime('%H:%M:%S')}] !!! TUNNEL URL CHANGED: {last_url} -> {url}", flush=True)
                    else:
                        print(f"[monitor {time.strftime('%H:%M:%S')}] tunnel url: {url}", flush=True)
                    last_url = url
            now = time.time()
            if args.heartbeat and now - last_hb >= args.heartbeat:
                last_hb = now
                print(f"[monitor {time.strftime('%H:%M:%S')}] alive | tunnel: {(last_url or '?').replace('ws://', 'wss://').replace(':80', ':443')} | last: {last_line}", flush=True)
            time.sleep(0.5)
        except KeyboardInterrupt:
            break
        except Exception as e:  # noqa: BLE001
            print(f"[monitor] error: {e}", flush=True)
            time.sleep(2)


if __name__ == "__main__":
    main()

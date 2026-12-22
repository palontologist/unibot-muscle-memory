#!/usr/bin/env python3
"""Audit the grasp supervisor / calibration across all 32 UniBot tasks.

Replays every saved flight record (artifacts/unibot/brain/flights/<task>/*.jsonl)
through BimanualGraspSupervisor and reports, per task:

  * gripper command scale (open mode, closing cluster, min command)
  * whether the current calibration (close_cmd_max) ever fires `closing`
  * verified-hold / release counts under the current config
  * a suggested close_cmd_max (2-cluster split of observed commands) and
    verified-hold / release counts under the suggested config
  * measured gripper-width scale vs calibrated held_width (unit mismatch flag)
  * training-label red flags: percentile segmentation ratio, phases without
    vision, mixed phase image sizes
  * calibration fields missing in calibration.json / manifest

Writes:
  docs/supervisor-audit-<date>.md
  artifacts/unibot/logs/supervisor_audit_<date>.json

Usage:
  .venv/bin/python scripts/audit_supervisor.py [--date 20261222]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from unibot.brain.skills import BimanualGraspSupervisor, TaskCalibration  # noqa: E402

BRAIN = ROOT / "artifacts" / "unibot" / "brain"
FLIGHTS = BRAIN / "flights"
SOFT_TASKS = {
    "PaperCupStacking", "ArrangeTestTubes", "PlacePhotoFrame", "OrganizeTools",
    "ColorArrangement", "SyringeWaterTransfer", "ConveyorSorting", "ZipUp",
}


def suggest_threshold(cmds):
    """Split commands into open (~4.4) vs closing clusters; return close_cmd_max."""
    a = np.asarray([c for c in cmds if np.isfinite(c)], dtype=np.float32)
    if a.size < 20:
        return None, None, None
    lo, hi = float(np.percentile(a, 2)), float(np.percentile(a, 98))
    # 1-D 2-means
    c0, c1 = lo, hi
    for _ in range(20):
        mid = 0.5 * (c0 + c1)
        m = a <= mid
        if not m.any() or m.all():
            break
        n0, n1 = float(a[m].mean()), float(a[~m].mean())
        if abs(n0 - c0) < 1e-4 and abs(n1 - c1) < 1e-4:
            c0, c1 = n0, n1
            break
        c0, c1 = n0, n1
    mid = 0.5 * (c0 + c1)
    return round(float(mid), 2), round(c0, 2), round(c1, 2)


def replay(rows, close_cmd_max, verify_frames, use_soft, calibrated_width=False,
           held_width=None, right_held_width=None, width_repeatable=False):
    """Replay rows through BimanualGraspSupervisor; return summary counters."""
    calib = TaskCalibration(
        name="audit", close_cmd_max=float(close_cmd_max), gap_on=0.15, gap_off=0.08,
        held_width=held_width, right_held_width=right_held_width,
        width_repeatable=bool(width_repeatable and held_width is not None),
        right_width_repeatable=bool(width_repeatable and right_held_width is not None),
    )
    sup = BimanualGraspSupervisor(calib=calib, verify_frames=int(verify_frames))
    holds = releases = itv = closing = 0
    signs = Counter()
    for r in rows:
        lc = r.get("lcmd"); lm = r.get("lmeas"); rc = r.get("rcmd"); rm = r.get("rmeas")
        if None in (lc, lm, rc, rm):
            continue
        if float(lc) <= close_cmd_max or float(rc) <= close_cmd_max:
            closing += 1
        ls = use_soft
        rs = use_soft
        sup.step(float(lc), float(lm), float(rc), float(rm), left_soft=ls, right_soft=rs)
        s = sup.sign
        signs[s] += 1
        if s == "CONTACT_VERIFIED":
            holds += 1
        elif s == "PLACE_AND_RELEASE":
            releases += 1
        if sup.intervening:
            itv += 1
    return {
        "closing_steps": closing, "hold_steps": holds, "release_steps": releases,
        "interventions": itv, "signs": dict(signs),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="20261222")
    args = ap.parse_args()

    cal_doc = json.loads((BRAIN / "calibration.json").read_text())
    cal = cal_doc.get("tasks", {})
    report = {}

    for task in sorted(cal):
        short = task.replace("G1_Dex1_", "")
        row = cal[task]
        man_p = BRAIN / "tasks" / task / "manifest.json"
        m = json.loads(man_p.read_text()) if man_p.exists() else {}
        files = sorted(glob.glob(str(FLIGHTS / task / "*.jsonl")))
        rows = []
        eps = 0
        for f in files:
            try:
                rr = [json.loads(l) for l in open(f).read().splitlines()[1:] if l.strip()]
            except Exception:
                continue
            if rr:
                rows.extend(rr)
                eps += 1
        cmds, meas = [], []
        for r in rows:
            for k in ("lcmd", "rcmd"):
                v = r.get(k)
                if v is not None:
                    cmds.append(float(v))
            for k in ("lmeas", "rmeas"):
                v = r.get(k)
                if v is not None:
                    meas.append(float(v))
        entry = {
            "task": task, "episodes": eps, "steps": len(rows),
            "has_flights": eps > 0,
        }
        # --- training label flags
        seg = (m.get("segment_methods") or {})
        total_seg = sum(int(v) for v in seg.values()) or 0
        perc = int(seg.get("percentile", 0))
        entry["segment_methods"] = seg
        entry["percentile_ratio"] = round(perc / total_seg, 3) if total_seg else None
        phases = []
        p_nv = []
        p_sizes = set()
        for ph in m.get("phases", []):
            pid = ph.get("id")
            f = BRAIN / "tasks" / task / ph.get("engram_file", "")
            sz = None
            vis = bool(ph.get("uses_vision"))
            if f.exists():
                try:
                    import torch
                    ck = torch.load(f, map_location="cpu", weights_only=False)
                    cfg = ck.get("config", {})
                    vis = bool(cfg.get("use_vision", vis))
                    sz = cfg.get("image_size") if vis else None
                except Exception:
                    pass
            phases.append({"id": pid, "uses_vision": vis, "image_size": sz})
            if not vis:
                p_nv.append(pid)
            elif sz:
                p_sizes.add(int(sz))
        entry["phases"] = phases
        entry["blind_phases"] = p_nv
        entry["image_sizes"] = sorted(p_sizes)

        # --- calibration fields + replay
        cur_cc = row.get("close_cmd_max")
        cur_cc_eff = float(cur_cc) if cur_cc is not None else 0.5
        entry["calibration_fields_present"] = {
            k: row.get(k) is not None
            for k in ("close_cmd_max", "gap_on", "gap_off", "held_width",
                      "right_held_width", "width_repeatable")
        }
        entry["manifest_calibration"] = m.get("calibration")
        if rows and cmds:
            a = np.asarray(cmds, dtype=np.float32)
            entry["cmd_min"] = round(float(a.min()), 3)
            entry["cmd_p02"] = round(float(np.percentile(a, 2)), 3)
            entry["cmd_p50"] = round(float(np.percentile(a, 50)), 3)
            entry["cmd_p98"] = round(float(np.percentile(a, 98)), 3)
            entry["cmd_close_le_0.5"] = int((a <= 0.5).sum())
            thr, c_lo, c_hi = suggest_threshold(cmds)
            entry["suggested_close_cmd_max"] = thr
            entry["cmd_cluster_close"] = c_lo
            entry["cmd_cluster_open"] = c_hi
            me = np.asarray(meas, dtype=np.float32)
            entry["meas_q10"] = round(float(np.percentile(me, 10)), 3)
            entry["meas_q50"] = round(float(np.percentile(me, 50)), 3)
            entry["meas_q90"] = round(float(np.percentile(me, 90)), 3)
            calib_held = row.get("held_width")
            entry["calib_held_width"] = calib_held
            if calib_held is not None and me.size:
                # rough unit-mismatch heuristic vs measured closing widths
                entry["width_scale_mismatch"] = bool(abs(float(calib_held) - float(entry["meas_q10"])) > 1.0)
            else:
                entry["width_scale_mismatch"] = False
            # replay current config (soft only for the known soft list)
            soft = short in SOFT_TASKS
            entry["current_config"] = replay(
                rows, cur_cc_eff, 20 if short != "ColorArrangement" else 6, soft,
                held_width=row.get("held_width"),
                right_held_width=row.get("right_held_width"),
                width_repeatable=bool(row.get("width_repeatable") or row.get("right_width_repeatable")),
            )
            # replay suggested config: threshold, verify_frames=6, width checks off
            # (scale mismatch means width gating needs recalibration)
            if thr is not None:
                entry["suggested_config"] = replay(rows, thr, 6, True)
                # also with verify_frames=14 (no soft shortcut)
                entry["suggested_hard_only"] = replay(rows, thr, 20, False)
            if cur_cc_eff != 3.0 or short != "ColorArrangement":
                entry["same_as_color_fix"] = False
        report[task] = entry

    # ---------------- markdown report
    L = []
    L.append(f"# Supervisor / calibration audit — {args.date}")
    L.append("")
    L.append("Replayed all saved flight records through BimanualGraspSupervisor.")
    L.append("")
    L.append("## Summary")
    with_f = [t for t, e in report.items() if e["has_flights"]]
    no_f = [t for t, e in report.items() if not e["has_flights"]]
    inert = []
    zero_hold = []
    mismatch = []
    for t, e in report.items():
        if not e["has_flights"]:
            continue
        cc = e["current_config"]
        if cc["closing_steps"] == 0:
            inert.append(t.replace("G1_Dex1_", ""))
        elif cc["hold_steps"] == 0:
            zero_hold.append(t.replace("G1_Dex1_", ""))
        if e.get("width_scale_mismatch"):
            mismatch.append(t.replace("G1_Dex1_", ""))
    L.append(f"- Tasks with flight data: {len(with_f)}/32; no flights: {', '.join(t.replace('G1_Dex1_','') for t in no_f) or 'none'}")
    L.append(f"- **Supervisor never sees a close command (inert)**: {', '.join(inert) or 'none'}")
    L.append(f"- **Sees closes but 0 verified holds (width/ceiling rejects)**: {', '.join(zero_hold) or 'none'}")
    L.append(f"- **held_width vs measured-width scale mismatch**: {', '.join(mismatch) or 'none'}")
    L.append("")
    L.append("## Per task")
    hdr = ("| task | ep | cur cc | closing | holds | rel | cmd min | cmd p50 | suggested cc | sug holds | sug rel | width mismatch | pct seg | blind phases | img sizes |")
    L.append(hdr)
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---|---|")
    for t in sorted(report):
        e = report[t]
        short = t.replace("G1_Dex1_", "")
        cur = e.get("current_config") or {}
        sug = e.get("suggested_config") or {}
        cc = e.get("calibration_fields_present", {}).get("close_cmd_max")
        L.append(
            f"| {short} | {e['episodes']} | {e.get('calibration_fields_present') and (3.0 if short=='ColorArrangement' else (0.5 if cc else 'dflt'))} | "
            f"{cur.get('closing_steps','-')} | {cur.get('hold_steps','-')} | {cur.get('release_steps','-')} | "
            f"{e.get('cmd_min','-')} | {e.get('cmd_p50','-')} | {e.get('suggested_close_cmd_max','-')} | "
            f"{sug.get('hold_steps','-')} | {sug.get('release_steps','-')} | "
            f"{'YES' if e.get('width_scale_mismatch') else ''} | "
            f"{e.get('percentile_ratio','-')} | {','.join(str(x) for x in e.get('blind_phases') or []) or '-'} | "
            f"{','.join(str(x) for x in e.get('image_sizes') or []) or '-'} |"
        )
    L.append("")
    L.append("Notes: `suggested cc` = midpoint of 2-means split of observed gripper commands; "
             "`sug holds/rel` = replay with suggested cc + soft verify frames=6 + width gate disabled. "
             "Percentile ratio = share of demos whose phases were split by trajectory percentile rather than real contact events.")
    md = ROOT / "docs" / f"supervisor-audit-{args.date}.md"
    md.write_text("\n".join(L) + "\n")
    js = ROOT / "artifacts" / "unibot" / "logs" / f"supervisor_audit_{args.date}.json"
    js.write_text(json.dumps(report, indent=2, default=str))
    print("\n".join(L[:40]))
    print(f"\nwrote {md}\nwrote {js}")


if __name__ == "__main__":
    main()

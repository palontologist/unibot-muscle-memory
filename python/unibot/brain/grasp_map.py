"""Grasp-aim map: tiny per-task ridge regression from a YOLO box to grasp joints.

The engrams know HOW to move (approach shape, lift, place) but not WHERE the
object currently is. The annotator (scripts/yolo_annotate.py) produced, for
many demo moments, the pair:

    box (u, v, w, h in the head camera)   at an approach frame
    state_grasp (16 joints)               at the frame the jaws verified contact

Fitting a linear map between them gives the brain its aim: at runtime, detect
the object, predict the grasp posture, and let phase-0 drive toward it instead
of toward frozen dataset coordinates.

Why this is nearly free:
  * ridge on ~40 features, 16 targets: closed form, milliseconds, one npz per
    task (~40 KB);
  * the detector (yolov8n) is pretrained and shared across all tasks;
  * evaluation is against the constant-aim baseline (mean grasp pose of the
    task). If box->aim regression beats "just use the average pose", the object
    really moved in the demo data and the map is learning where.

Runtime usage (router, later):
    gm = GraspMaps.load()                     # cached, per task
    target16 = gm.predict(task, box, img_wh, state_now16)   # None if unreliable
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
GRASP_DIR = REPO_ROOT / "artifacts" / "unibot" / "brain" / "grasp_map"

# COCO classes that plausibly name each task's target object (first match wins
# in box selection; empty means "trust whatever conf says", the fit filter and
# the runtime conf gate still apply).
CLASS_HINTS: dict[str, list[str]] = {
    "OrganizeBookshelf": ["book"],
    "HangCup": ["cup"],
    "StoreCups": ["cup"],
    "PaperCupStacking": ["cup"],
    "StackBowls": ["bowl"],
    "SyringeWaterTransfer": ["cup", "bottle"],
    "FruitCollection": ["apple", "banana", "orange"],
    "FruitSorting": ["apple", "banana", "orange"],
    "PackPhone": ["cell phone"],
    "StoreEarphones": ["cell phone"],
    "PackBag": ["backpack"],
    "PlacePhotoFrame": ["tv", "laptop"],
    "SpellRobot": ["book", "cell phone"],
    "ColorArrangement": [],
    "OrganizeTools": [], "ToolboxStorage": [], "Unlock": [],
    "PlugCharger": [], "PlugInEthernet": [], "DisconnectEthernet": [],
    "ZipUp": [], "FoldTowel": [], "PackDoll": [], "OrganizePencilCase": [],
    "OrganizeStationery": [], "PickOutBatteries": [], "RemovePinnedNote": [],
    "StorePaddle": [], "ConveyorSorting": [], "ArrangeTestTubes": [],
    "PourOutMedicine": ["bottle", "cup"], "ArrangePlates": ["bowl"],
}

N_DIMS = 16
RIDGE = 1.0            # L2 on standardized features
MIN_CONF = 0.25        # runtime gate for trusting a box


def _feat(box_xyxy: list[float], img_wh: list[int], state_now) -> np.ndarray:
    x1, y1, x2, y2 = box_xyxy
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    u = (x1 + x2) / 2.0 / img_wh[0]
    v = (y1 + y2) / 2.0 / img_wh[1]
    wn, hn = w / img_wh[0], h / img_wh[1]
    return np.concatenate([[u, v, wn, hn, np.log(w), np.log(h)],
                           np.asarray(state_now, np.float32)]).astype(np.float32)


def pick_box(boxes: list[dict], task: str) -> dict | None:
    """The one detection we believe is the target object."""
    hints = []
    for key, classes in CLASS_HINTS.items():
        if key in task:
            hints = classes
            break
    cand = [b for b in boxes if b["conf"] >= MIN_CONF]
    if not cand:
        return None
    if hints:
        hit = [b for b in cand if b["cls"] in hints]
        if hit:
            return max(hit, key=lambda b: b["conf"])
    return max(cand, key=lambda b: b["conf"])


def fit_task(jsonl_path: Path, val_frac: float = 0.2) -> dict | None:
    recs = [json.loads(line) for line in jsonl_path.read_text().splitlines()]
    X, Y, eps = [], [], []
    for r in recs:
        b = pick_box(r["boxes"], r["task"])
        if b is None:
            continue
        X.append(_feat(b["xyxy"], r["img"], r["state_now"]))
        Y.append(np.asarray(r["state_grasp"], np.float32))
        eps.append(r["ep"])
    if len(X) < 12:
        print(f"{jsonl_path.name}: only {len(X)} usable detections, skipping")
        return None
    X = np.stack(X); Y = np.stack(Y); eps = np.asarray(eps)
    u_eps = np.unique(eps)
    val_eps = max(2, int(round(len(u_eps) * val_frac)))
    val_mask = np.isin(eps, u_eps[::max(1, len(u_eps) // val_eps)][:val_eps])
    tr = ~val_mask

    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xs = (X - mu) / sd
    ym = Y[tr].mean(0)

    def _ridge(Xtr, Ytr, Xva):
        A = np.hstack([Xtr, np.ones((len(Xtr), 1))])
        lam = RIDGE * np.eye(A.shape[1]); lam[-1, -1] = 0.0
        W = np.linalg.solve(A.T @ A + lam, A.T @ (Ytr - ym))
        return np.hstack([Xva, np.ones((len(Xva), 1))]) @ W + ym

    # The engram already maps state -> motion. The aim map only earns its
    # keep if the BOX adds predictive power beyond the current joints:
    # ablate the 6 box features vs state-only, same train/val split.
    n_box = 6
    pred_full = _ridge(Xs[tr], Y[tr], Xs[val_mask])
    pred_state = _ridge(Xs[tr][:, n_box:], Y[tr], Xs[val_mask][:, n_box:])
    pred_const = np.tile(ym, (int(val_mask.sum()), 1))
    e_full = float(np.abs(pred_full - Y[val_mask]).mean())
    e_state = float(np.abs(pred_state - Y[val_mask]).mean())
    e_const = float(np.abs(pred_const - Y[val_mask]).mean())

    W_full = None
    A = np.hstack([Xs[tr], np.ones((int(tr.sum()), 1))])
    lam = RIDGE * np.eye(A.shape[1]); lam[-1, -1] = 0.0
    W_full = np.linalg.solve(A.T @ A + lam, A.T @ (Y[tr] - ym))

    out = {
        "task": jsonl_path.stem, "samples": int(len(X)), "detections": int(len(recs)),
        "mu": mu, "sd": sd, "W": W_full, "ym": ym,
        "val_mae_full": e_full, "val_mae_state_only": e_state,
        "val_mae_constant": e_const,
        "beats_state_only": bool(e_full < e_state * 0.97),
    }
    np.savez_compressed(jsonl_path.with_suffix(".npz"), mu=mu, sd=sd, W=W_full, ym=ym,
                        task=out["task"], samples=out["samples"])
    gain = 100 * (e_state - e_full) / e_state if e_state > 0 else 0.0
    print(f"{out['task']:34} n={out['samples']:4d}  val MAE  box+state {e_full:.4f} | "
          f"state-only {e_state:.4f} | constant {e_const:.4f}  "
          f"-> box adds {gain:+.1f}%  {'LEARNED' if out['beats_state_only'] else 'no gain'}")
    return out


class GraspMaps:
    """Runtime holder of fitted aim maps (lazy per task)."""

    _cache: dict[str, dict] = {}

    @classmethod
    def load(cls, task: str) -> dict | None:
        if task in cls._cache:
            return cls._cache[task]
        p = GRASP_DIR / f"{task}.npz"
        if not p.exists():
            return None
        d = dict(np.load(p))
        d["task"] = str(d["task"])
        cls._cache[task] = d
        return d

    @classmethod
    def predict(cls, task: str, boxes: list[dict], img_wh, state_now):
        """Grasp-time joint target (16,) for the current box, or None."""
        m = cls.load(task)
        if m is None:
            return None
        b = pick_box(boxes, task)
        if b is None:
            return None
        f = _feat(b["xyxy"], img_wh, state_now)[None]
        return ((f - m["mu"]) / m["sd"]).pad(((0, 0), (0, 1))) @ m["W"] + m["ym"]


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] != "fit":
        print(__doc__)
        return 2
    files = sorted(GRASP_DIR.glob("*.jsonl"))
    if len(sys.argv) > 2:
        only = set(sys.argv[2].split(","))
        files = [f for f in files if any(o in f.stem for o in only)]
    results = [fit_task(f) for f in files]
    ok = [r for r in results if r and r["beats_state_only"]]
    print(f"\n{len(ok)}/{len([r for r in results if r])} tasks: box adds aim information beyond state")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

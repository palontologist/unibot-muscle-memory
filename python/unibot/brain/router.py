"""Brain Router: cortex-level task resolution, phase execution, engram caching.

This is the "Cortex Router & Sign Detector" of the brain architecture. On every
control step it:

  1. resolves the language instruction to one of the 32 task engram folders
     (`artifacts/unibot/brain/tasks/<Task>/`),
  2. reads the bimanual proprioceptive signs (BimanualGraspSupervisor) to know
     whether the current phase succeeded "the right way",
  3. dispatches to the phase micro-reflex engram for that phase
     (phase0_approach / phase1_grasp_and_lift / phase2_place_and_release),
     falling back to the pooled multi-task policy for tasks without engrams,
  4. records the decision to the Episode Flight Recorder.

Phase state machine (driven by the sign, cycles per sub-pick):

    PRE_CONTACT        -> phase 0  (approach; vision matters most here)
    CONTACT_VERIFIED   -> phase 1  (transport; pure muscle-memory reflex)
    PLACE_AND_RELEASE  -> phase 2  (release + retract)
    RECOVERY_REOPEN    -> phase 0  (miss / wrong width: re-open, re-aim, retry)

Engram files are loaded lazily and cached, so a steady-state get_action is one
small transformer forward pass (~150-450 KB of weights, embed_dim 64-96,
num_loops 4) plus pure-Python sign logic -- well under 10 ms on this CPU.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from unibot.brain.flight_recorder import FlightRecorder
from unibot.brain.skills import (
    BimanualGraspSupervisor,
    TaskCalibration,
    load_calibration,
    resolve_task,
)
from unibot.brain.task_monitor import TaskSubgoalMonitor
from unibot.brain.capabilities import CapabilityRegistry
from unibot.brain.perception import PerceptionService
from unibot.brain.affordances import AffordanceEngine
from unibot.brain.verifier import GoalVerifier
from unibot.brain.planner import SimplePlanner
from unibot.brain.skill_binding import SkillBinder
from unibot.brain.skill_executor import SkillExecutor
from unibot.brain.mission import compile_mission
from unibot.brain.skill_contracts import SkillLibrary
from unibot.brain.knowledge_bank import KnowledgeBank
from unibot.brain.color_servo import ColorArrangementServo
from unibot.muscle_memory import MuscleMemoryPolicy, hash_tokens

REPO_ROOT = Path(__file__).resolve().parents[3]
BRAIN_DIR = REPO_ROOT / "artifacts" / "unibot" / "brain"
FALLBACK_CKPT = REPO_ROOT / "artifacts" / "unibot" / "muscle_memory_challenge.pt"

SIGN_TO_PHASE = {
    "PRE_CONTACT": 0,
    "CONTACT_VERIFIED": 1,
    "PLACE_AND_RELEASE": 2,
    "RECOVERY_REOPEN": 0,
}

# After a release, the PLACE_AND_RELEASE sign persists (nothing is held, nothing
# is closing) until the policy closes a jaw again. In a multi-pick task the
# next approach must not wait for that: after this many control steps (~1.5 s)
# of completion/retract the router re-arms Phase 0 so the approach engram runs
# and closes on the next object.
DEFAULT_PLACE_DWELL_STEPS = 45

LANG_VOCAB_ENGRAM = 512   # engrams hash language into a small private vocab
LANG_VOCAB_GLOBAL = 4096  # the pooled fallback policy keeps the global vocab


def _build_model(cfg: dict) -> MuscleMemoryPolicy:
    return MuscleMemoryPolicy(
        action_chunk_size=cfg["action_chunk_size"],
        proprio_horizon=cfg["proprio_horizon"],
        num_loops=cfg["num_loops"],
        embed_dim=cfg["embed_dim"],
        use_vision=cfg.get("use_vision", False),
        lang_vocab=cfg.get("lang_vocab", LANG_VOCAB_GLOBAL),
        lang_max_tokens=cfg.get("lang_max_tokens", 12),
        num_cameras=cfg.get("num_cameras", 1),
        image_size=cfg.get("image_size", 128),
        patch_size=cfg.get("patch_size", 16),
    )


def _load_ckpt(path: Path) -> tuple[MuscleMemoryPolicy, dict, dict]:
    """Load a checkpoint (fp16-compressed or fp32) into an eval-mode model."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = _build_model(ck["config"])
    sd = ck["model"]
    if ck["config"].get("half_saved"):
        sd = {k: v.float() for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, ck.get("stats", {}), ck["config"]


@dataclass
class EngramBundle:
    """Cached per-task weights: one model per phase + shared normalization stats."""
    task: str
    manifest: dict
    phases: dict[int, MuscleMemoryPolicy]      # phase_id -> model (missing = fallback)
    stats: dict[int, dict[str, np.ndarray]]    # phase_id -> stats used at train time
    calib: TaskCalibration | None


class BrainRouter:
    """Resolves task, tracks phase signs, dispatches engrams, records flights."""

    def __init__(
        self,
        brain_dir: str | Path = BRAIN_DIR,
        fallback_ckpt: str | Path = FALLBACK_CKPT,
        use_supervisor: bool = True,
        record_flights: bool = True,
        flight_dir: str | Path | None = None,
        lang_vocab_global: int = LANG_VOCAB_GLOBAL,
        place_dwell_steps: int = DEFAULT_PLACE_DWELL_STEPS,
        vision_cams: tuple[str, ...] = ("observation.images.cam_left_high",),
        record_images: bool = True,
        image_stride: int = 2,
        blind_escalate: bool | None = None,
        blind_cycle: tuple[int, int, int, int] | None = None,
    ):
        self.brain_dir = Path(brain_dir)
        self.fallback_ckpt = Path(fallback_ckpt)
        self.use_supervisor = use_supervisor
        self.lang_vocab_global = lang_vocab_global
        self.place_dwell_steps = place_dwell_steps
        self.vision_cams = tuple(vision_cams)
        self.record_images = record_images
        # Blind escalation: when the sign stays PRE_CONTACT (a grasp that never
        # verifies — e.g. a perturbed object a proprio-only engram cannot find),
        # cycling phase 0 forever scores nothing. Instead run the whole
        # attempt open-loop on a timer: approach -> grasp/lift -> place ->
        # re-approach. Any real contact/RELEASE evidence instantly takes over.
        if blind_escalate is None:
            blind_escalate = os.environ.get("UNIBOT_BLIND_ESCALATE", "1") not in ("0", "false", "False")
        if blind_cycle is None:
            raw = os.environ.get("UNIBOT_BLIND_CYCLE", "18,14,10,18")
            vals = [int(x) for x in raw.split(",") if x.strip()]
            if len(vals) != 4 or any(v <= 0 for v in vals):
                vals = [18, 14, 10, 18]
            blind_cycle = tuple(vals)
        self.blind_escalate = bool(blind_escalate)
        self.blind_cycle = blind_cycle  # (after, phase1, phase2, re_approach) steps
        self.calibration = load_calibration(self.brain_dir / "calibration.json")
        self.recorder = FlightRecorder(
            enabled=record_flights,
            frame_stride=max(1, image_stride),
            **({"root": Path(flight_dir)} if flight_dir else {}),
        )
        # Vision aim assist (phase 0): steer blind engrams toward the visually
        # detected target using real-robot flight priors — "like OrganizeBookshelf"
        # vision guidance but runtime/geometric and fail-open (no cv2/YOLO required).
        self.vision_aim = os.environ.get("UNIBOT_VISION_AIM", "1") not in ("0", "false", "False")
        self.vision_aim_gain = float(os.environ.get("UNIBOT_VISION_AIM_GAIN", "0.9"))
        self.vision_aim_clamp = float(os.environ.get("UNIBOT_VISION_AIM_CLAMP", "0.18"))
        self.vision_aim_stride = max(1, int(os.environ.get("UNIBOT_VISION_AIM_STRIDE", "4")))
        self._flight_calib_paths = [
            self.brain_dir / "flight_calibration.json",
            Path(__file__).resolve().parent / "flight_calibration.json",
        ]
        self._flight_calib = None
        self._aim_dq = np.zeros(14, np.float32)
        self._aim_last_step = -999
        # Residual aim adapter (YOLO box + crop -> Δchunk), lazy + fail-open.
        self._aim_adapters = {}
        self._yolo = None
        self._yolo_ok = None  # None=untried, False=unavailable, True=ready

        self.color_servo_enabled = os.environ.get("UNIBOT_COLOR_SERVO", "1") not in ("0", "false", "False")
        self.color_servo: ColorArrangementServo | None = None
        self._bundles: dict[str, EngramBundle | None] = {}
        self._fallback: tuple[MuscleMemoryPolicy, dict] | None = None
        self._lang_cache: dict[tuple[int, str], np.ndarray] = {}

        self.bundle: EngramBundle | None = None
        self.supervisor: BimanualGraspSupervisor | None = None
        self.monitor: TaskSubgoalMonitor | None = None
        self.instruction: str | None = None
        self._resolved: bool = False
        self.phase: int = 0
        self.sign: str = "PRE_CONTACT"
        self.step_count: int = 0
        self._place_dwell: int = 0
        self._blind_run: int = 0
        self._verified_hold: int = 0
        self._frozen: np.ndarray | None = None
        self.setup: dict = {}

        # Generalized capability/perception/planning/verifier layer (fail-open).
        self.scene_graph_enabled = os.environ.get("UNIBOT_SCENE_GRAPH", "1") not in ("0", "false", "False")
        self.capabilities = CapabilityRegistry.load()
        self.perception = PerceptionService(cameras=list(self.vision_cams)) if self.scene_graph_enabled else None
        self.affordances = AffordanceEngine(self.capabilities)
        self.verifier = GoalVerifier()
        self.planner = SimplePlanner()
        self.skill_binder = SkillBinder(self.capabilities)
        self.skill_executor = SkillExecutor()
        self.skill_library = SkillLibrary()
        self.knowledge_bank = KnowledgeBank()
        self.mission = None
        self.scene_graph = None
        self.subgoals = []
        self._planned_instruction = None

    def _load_setup(self, task: str | None) -> dict:
        """Load embodiment/setup context for a task (constraints, workspace, notes)."""
        setup: dict = {}
        if not task:
            return setup
        candidates = [
            self.brain_dir / "tasks" / task / "setup.json",
            self.brain_dir / "setup" / f"{task}.json",
        ]
        for p in candidates:
            try:
                if p.exists():
                    data = json.loads(p.read_text())
                    if isinstance(data, dict):
                        setup = data
                    break
            except Exception:
                continue
        # Env overrides keep runtime configurable without editing files.
        try:
            _amin = os.environ.get("UNIBOT_ACTION_MIN")
            _amax = os.environ.get("UNIBOT_ACTION_MAX")
            if _amin:
                setup["action_min"] = [float(x) for x in _amin.split(",")]
            if _amax:
                setup["action_max"] = [float(x) for x in _amax.split(",")]
        except Exception:
            pass
        return setup

    # ------------------------------------------------------------------ task

    def _load_fallback(self) -> tuple[MuscleMemoryPolicy, dict]:
        if self._fallback is None:
            model, stats, _ = _load_ckpt(self.fallback_ckpt)
            self._fallback = (model, stats)
        return self._fallback

    def _load_bundle(self, task: str) -> EngramBundle | None:
        """Load (and cache) a task's manifest + whatever phase engrams exist."""
        if task in self._bundles and self._bundles[task] is not None:
            return self._bundles[task]
        tdir = self.brain_dir / "tasks" / task
        manifest_path = tdir / "manifest.json"
        bundle = None
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text())
                phases: dict[int, MuscleMemoryPolicy] = {}
                stats: dict[int, dict] = {}
                for ph in manifest.get("phases", []):
                    f = tdir / ph["engram_file"]
                    if f.exists():
                        m, st, _ = _load_ckpt(f)
                        phases[ph["id"]] = m
                        stats[ph["id"]] = st
                bundle = EngramBundle(
                    task=task,
                    manifest=manifest,
                    phases=phases,
                    stats=stats,
                    calib=self.calibration.get(task),
                )
            except Exception as e:  # noqa: BLE001 - corrupt engram must not kill serving
                print(f"[brain] failed to load engrams for {task}: {e}", flush=True)
                bundle = None
        self._bundles[task] = bundle
        return bundle

    def resolve(self, instruction: str) -> None:
        """Bind router state to the instruction's task (idempotent per episode)."""
        if instruction == self.instruction and self._resolved:
            return
        self.instruction = instruction
        self._resolved = True
        calib = resolve_task(instruction, self.calibration)
        task = calib.name if calib else None
        self.bundle = self._load_bundle(task) if task else None
        self.setup = self._load_setup(task)
        self.monitor = TaskSubgoalMonitor.load(self.brain_dir, task)
        self.color_servo = None
        if self.color_servo_enabled and task == "G1_Dex1_ColorArrangement":
            self.color_servo = ColorArrangementServo()
        if self.use_supervisor:
            default_vf = getattr(calib, "verified_frames", 20) if calib is not None else 20
            vf = int(os.environ.get("UNIBOT_VERIFY_FRAMES", str(default_vf)))
            self.supervisor = BimanualGraspSupervisor(calib=calib, verify_frames=vf)
        else:
            self.supervisor = None
        self.phase = 0
        self.sign = "PRE_CONTACT"
        self.step_count = 0
        self._blind_run = 0
        self._verified_hold = 0
        self._aim_dq = np.zeros(14, np.float32)
        self._aim_last_step = -999
        self._frozen = None
        self.scene_graph = None
        self.subgoals = []
        self.mission = None
        self._planned_instruction = None
        if self.perception is not None:
            try:
                self.perception.reset()
            except Exception:
                pass
        if hasattr(self, "skill_executor") and self.skill_executor is not None:
            try:
                self.skill_executor.reset()
            except Exception:
                pass
        self.recorder.start_episode(task, instruction)

    # ----------------------------------------------------------------- input

    def _language(self, text: str, vocab: int) -> torch.Tensor:
        key = (vocab, text)
        ids = self._lang_cache.get(key)
        if ids is None:
            ids = np.array(hash_tokens(text, vocab, 12), dtype=np.int64)
            self._lang_cache[key] = ids
        return torch.from_numpy(ids)[None]

    @staticmethod
    def _proprio(obs: dict, stats: dict) -> torch.Tensor:
        def get(key):
            a = np.asarray(obs[key], dtype=np.float32)
            return a.reshape(-1, a.shape[-1])

        state = np.concatenate(
            [
                get("observation.state.left_arm"),
                get("observation.state.right_arm"),
                get("observation.state.left_gripper"),
                get("observation.state.right_gripper"),
            ],
            axis=1,
        )  # (4, 16)
        norm = (state - stats["state_mean"][None]) / (stats["state_std"][None] + 1e-6)
        return torch.from_numpy(norm.astype(np.float32))[None], state

    # ------------------------------------------------------------------ step

    def _pick_model(self, use_vision: bool) -> tuple[MuscleMemoryPolicy, dict, str, int]:
        """(model, stats, label, lang_vocab) for the current phase."""
        if self.bundle is not None and self.phase in self.bundle.phases:
            m = self.bundle.phases[self.phase]
            return (
                m,
                self.bundle.stats[self.phase],
                f"{self.bundle.task}/phase{self.phase}",
                m.lang_vocab,
            )
        model, stats = self._load_fallback()
        label = "fallback_challenge" if self.bundle is None else \
                f"{self.bundle.task}/phase{self.phase}->fallback"
        return model, stats, label, self.lang_vocab_global

    def _vision_frames(
        self, obs: dict, num_cameras: int = 1, image_size: int = 128
    ) -> torch.Tensor | None:
        """Build (1, num_cameras, 3, H, W) at the selected engram's size.

        Vision is a supporting tool: try configured camera keys and common
        aliases so frames are used when available, but return None (not an
        error) if unavailable so the reflex can run proprio-only.
        """
        def _resolve(cam_key: str):
            candidates = [cam_key]
            # Common naming variants across training/serving environments.
            if cam_key.startswith("observation.images."):
                base = cam_key.split("observation.images.", 1)[1]
                candidates += [base, f"observation.images.{base}"]
            else:
                candidates += [f"observation.images.{cam_key}"]
            # Known cross-names
            for alt in ("cam_left_high", "head_stereo_left",
                        "observation.images.cam_left_high",
                        "observation.images.head_stereo_left"):
                if alt not in candidates:
                    candidates.append(alt)
            for k in candidates:
                if k in obs and obs[k] is not None:
                    return obs[k]
            return None

        frames = []
        for cam_key in list(self.vision_cams)[:max(1, num_cameras)]:
            arr = _resolve(cam_key)
            if arr is None:
                continue
            try:
                arr = np.asarray(arr)
                while arr.ndim > 3:
                    arr = arr[-1]
                if arr.dtype != np.uint8:
                    arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
                if arr.ndim == 2:
                    arr = arr[..., None].repeat(3, axis=-1)
                if arr.shape[-1] != 3:
                    continue
                from PIL import Image
                img = Image.fromarray(arr, mode="RGB")
                image_size = max(16, int(image_size))
                img = img.resize((image_size, image_size), Image.BICUBIC)
                f = np.asarray(img, dtype=np.float32) / 255.0
                frames.append(np.transpose(f, (2, 0, 1)))
            except Exception:
                continue
        if not frames:
            return None
        # Ensure expected camera count (tile last frame if fewer provided)
        while len(frames) < max(1, num_cameras):
            frames.append(frames[-1])
        return torch.from_numpy(np.stack(frames[:max(1, num_cameras)])[None])

    # --------------------------------------------------------- vision aim assist
    def _load_flight_calib(self) -> dict:
        if self._flight_calib is not None:
            return self._flight_calib
        try:
            for p in getattr(self, "_flight_calib_paths", [self.brain_dir / "flight_calibration.json"]):
                if Path(p).exists():
                    self._flight_calib = json.loads(Path(p).read_text())
                    return self._flight_calib
            self._flight_calib = {}
        except Exception:
            self._flight_calib = {}
        return self._flight_calib

    @staticmethod
    def _obs_rgb(obs: dict, cam_key: str):
        arr = obs.get(cam_key)
        if arr is None:
            return None
        try:
            arr = np.asarray(arr)
            while arr.ndim > 3:
                arr = arr[-1]
            if arr.dtype != np.uint8:
                arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            if arr.shape[-1] != 3:
                return None
            return arr
        except Exception:
            return None

    @staticmethod
    def _saliency_centroid(rgb: np.ndarray):
        try:
            a = rgb.astype(np.float32) / 255.0
            mx = a.max(-1); mn = a.min(-1)
            sat = (mx - mn) / (mx + 1e-6)
            val = mx
            sal = sat * 0.7 + (1.0 - np.abs(val - 0.5)) * 0.3
            sal = sal * (val > 0.05) * (val < 0.98)
            thr = float(np.quantile(sal, 0.85))
            mask = sal >= max(thr, 0.08)
            ys, xs = np.where(mask if mask.sum() >= 20 else sal >= float(np.quantile(sal, 0.70)))
            if len(xs) == 0:
                return None
            h, w = sal.shape
            return float(xs.mean() / max(w - 1, 1)), float(ys.mean() / max(h - 1, 1))
        except Exception:
            return None

    def _vision_aim_delta(self, obs: dict) -> np.ndarray:
        """Bounded arm delta (14,) to steer phase-0 reach toward visual target."""
        dq = np.zeros(14, np.float32)
        if not self.vision_aim or self.bundle is None:
            return dq
        if self.color_servo is not None:
            try:
                return self.color_servo.aim_delta(self.phase)
            except Exception:
                return np.zeros(14, np.float32)
        if self.phase != 0:
            return dq
        try:
            cam = self.vision_cams[0] if self.vision_cams else "observation.images.cam_left_high"
            rgb = self._obs_rgb(obs, cam)
            if rgb is None:
                return dq
            c = self._saliency_centroid(rgb)
            if c is None and self.scene_graph is None:
                return dq
            u, v = c if c is not None else (0.5, 0.55)
            fc = self._load_flight_calib().get("tasks", {}).get(self.bundle.task, {})
            ref = fc.get("visual_ref_centroid_cam_left_high")
            if not ref or "u" not in ref:
                # generic center ref (head cam)
                uref, vref = 0.5, 0.55
            else:
                uref, vref = float(ref["u"]), float(ref["v"])
            # Generalized scene-graph target override (open-vocab/YOLO detections).
            try:
                sg = getattr(self, "scene_graph", None)
                if sg is not None and getattr(sg, "objects", None):
                    target_id = (sg.targets or {}).get("current_id")
                    target_obj = None
                    if target_id:
                        target_obj = next((o for o in sg.objects if o.id == target_id), None)
                    if target_obj is None:
                        cur = (sg.targets or {}).get("current")
                        if cur:
                            target_obj = sg.best(cur)
                    if target_obj is None and self.instruction:
                        # fallback: try first prompt extracted by perception
                        pr = (sg.targets or {}).get("prompts") or []
                        for p in pr[:3]:
                            target_obj = sg.best(p)
                            if target_obj is not None:
                                break
                    if target_obj is not None and float(getattr(target_obj, "score", 0.0)) >= 0.25:
                        u, v = float(target_obj.uv[0]), float(target_obj.uv[1])
            except Exception:
                pass
            du, dv = float(u - uref), float(v - vref)
            # clamp image error influence
            du = float(np.clip(du, -0.35, 0.35))
            dv = float(np.clip(dv, -0.35, 0.35))
            g = self.vision_aim_gain
            # geometric nudge: distribute across proximal arm joints (heuristic,
            # bounded). left arm indices 0-6, right 7-13.
            dom = (self.bundle.manifest or {}).get("dominant_hand", "both")
            lgain = g if dom in ("left", "both", "none", None) else g * 0.35
            rgain = g if dom in ("right", "both", "none", None) else g * 0.35
            # (du>0 => target right in image) -> bias right/left arms differently;
            # keep small & clamped for safety.
            dq[0] += 0.35 * lgain * du; dq[1] += -0.20 * lgain * dv; dq[2] += 0.25 * lgain * du; dq[4] += -0.15 * lgain * dv
            dq[7] += -0.35 * rgain * du; dq[8] += -0.20 * rgain * dv; dq[9] += -0.25 * rgain * du; dq[11] += -0.15 * rgain * dv
            dq = np.clip(dq, -self.vision_aim_clamp, self.vision_aim_clamp).astype(np.float32)
            return dq
        except Exception:
            return dq

    # ------------------------------------------------ residual aim adapter (YOLO-safe)
    def _get_aim_adapter(self, task: str):
        if task in self._aim_adapters:
            return self._aim_adapters[task]
        try:
            from unibot.brain.aim_adapter import AimResidualAdapter, task_id as _tid
            for base in [self.brain_dir / "aim_adapter", Path(__file__).resolve().parent / "aim_adapter",
                         REPO_ROOT / "artifacts" / "unibot" / "brain" / "aim_adapter"]:
                p = base / f"{task}.pt"
                if p.exists():
                    ck = torch.load(p, map_location="cpu", weights_only=False)
                    cfg = ck.get("config", {})
                    m = AimResidualAdapter(**{k: v for k, v in cfg.items() if k in ("n_tasks","crop_dim","task_dim","chunk","adim","clamp")})
                    m.load_state_dict(ck["state_dict"]); m.eval()
                    self._aim_adapters[task] = (m, ck)
                    return self._aim_adapters[task]
        except Exception:
            pass
        self._aim_adapters[task] = None
        return None

    def _yolo_detect(self, rgb: np.ndarray):
        """YOLO-env-safe hook: returns boxes list or None. Fail-open if cv2/ultralytics unavailable."""
        if os.environ.get("UNIBOT_YOLO_AIM", "0") in ("0", "false", "False"):
            return None
        if self._yolo_ok is False:
            return None
        try:
            if self._yolo is None:
                from ultralytics import YOLO  # may fail on NixOS (cv2/libxcb) -> caught
                self._yolo = YOLO("yolov8n.pt")
                self._yolo_ok = True
            res = self._yolo.predict(rgb, imgsz=320, conf=0.2, verbose=False)
            boxes = []
            if res:
                for b in res[0].boxes:
                    xyxy = b.xyxy[0].tolist(); conf = float(b.conf[0]); cid = int(b.cls[0])
                    name = res[0].names.get(cid, str(cid))
                    boxes.append({"xyxy": xyxy, "conf": conf, "cls": name, "cid": cid})
            return boxes
        except Exception:
            self._yolo_ok = False
            self._yolo = None
            return None

    def _adapter_delta_chunk(self, obs: dict, base_a: np.ndarray, state16: np.ndarray) -> np.ndarray | None:
        """Residual Δchunk (8,16) from aim adapter when a YOLO box is available; else None."""
        if self.bundle is None or self.phase != 0:
            return None
        try:
            ad = self._get_aim_adapter(self.bundle.task)
            if ad is None:
                return None
            model_ad, _ck = ad
            cam = self.vision_cams[0] if self.vision_cams else "observation.images.cam_left_high"
            rgb = self._obs_rgb(obs, cam)
            if rgb is None:
                return None
            boxes = self._yolo_detect(rgb)
            if not boxes:
                return None
            from unibot.brain.grasp_map import pick_box
            from unibot.brain.aim_adapter import box_feat, task_id as _tid
            b = pick_box(boxes, self.bundle.task)
            if b is None:
                return None
            h, w = rgb.shape[:2]
            bx = box_feat(b, [w, h])
            # crop tensor
            from PIL import Image as _Im
            im = _Im.fromarray(rgb)
            x1,y1,x2,y2 = [float(v) for v in b["xyxy"]]
            cw,ch = x2-x1, y2-y1; cx,cy=(x1+x2)/2,(y1+y2)/2; s=max(cw,ch)*1.6+4
            crop = im.crop((max(0,int(cx-s/2)),max(0,int(cy-s/2)),min(w,int(cx+s/2)),min(h,int(cy+s/2)))).resize((32,32))
            ca = np.asarray(crop,np.float32)/255.0
            crop_t = torch.from_numpy(ca.transpose(2,0,1))[None]
            with torch.no_grad():
                dch = model_ad(
                    torch.from_numpy(bx)[None], crop_t,
                    torch.tensor([_tid(self.bundle.task)], dtype=torch.long),
                    torch.from_numpy(np.asarray(state16,np.float32))[None],
                    torch.from_numpy(np.asarray(base_a,np.float32))[None],
                )[0].numpy()
            return np.clip(dch, -0.25, 0.25).astype(np.float32)
        except Exception:
            return None

    def _apply_vision_aim(self, obs: dict, a: np.ndarray) -> np.ndarray:
        if not self.vision_aim:
            return a
        if self.color_servo is None and self.phase != 0:
            return a
        try:
            # refresh cached aim every stride steps (latency/CPU)
            stride = 1 if self.color_servo is not None else self.vision_aim_stride
            if (self.step_count - self._aim_last_step) >= stride or self._aim_last_step < 0:
                self._aim_dq = self._vision_aim_delta(obs)
                self._aim_last_step = self.step_count
            if np.any(self._aim_dq != 0):
                a = a.copy()
                a[:, :14] = a[:, :14] + self._aim_dq[None, :]
        except Exception:
            pass
        return a

    def _apply_phase(self) -> None:
        """Map sign -> phase, with blind-escalation + verified-carry release.

        Evidence first, but with a critical fix for verified grasps:
        - CONTACT_VERIFIED: run phase 1 (grasp/lift/carry) for `p1` steps, then
          advance to phase 2 so `phase2_place_and_release.pt` can open the
          gripper. `phase1` engrams are trained on closed-gripper transport only
          (segmenter mask[g:r]=1) while release lives in phase 2 (mask[r:r2]=2),
          so holding phase 1 forever after a real grasp never releases.
        - PLACE_AND_RELEASE: phase 2.
        - PRE_CONTACT / RECOVERY_REOPEN: no verified evidence — cycle
          0 -> 1 -> 2 -> 0 on a timer so blind approaches become full attempts
          instead of freezing in decayed phase-0 motion.
        """
        _, p1, p2, p0 = self.blind_cycle
        carry_budget = max(8, int(os.environ.get("UNIBOT_VERIFIED_CARRY", str(p1))))
        cs = getattr(self, "color_servo", None)
        carry_max = int(os.environ.get("UNIBOT_COLOR_CARRY_MAX", "48"))
        if cs is not None and getattr(cs, "regrasp", False) and self.sign != "CONTACT_VERIFIED":
            # A block sits just outside its slot, unheld and stalled. Go back to
            # the approach phase and pick it again instead of blind-releasing.
            self._blind_run = 0
            self._verified_hold = 0
            self.phase = 0
            return
        if self.sign == "CONTACT_VERIFIED":
            self._verified_hold += 1
            self._blind_run = 0
            if cs is not None and not cs.all_done():
                # stay in carry phase until the active block reaches its slot
                if self._verified_hold >= carry_budget and (cs.at_target() or self._verified_hold >= carry_max):
                    self.phase = 2
                else:
                    self.phase = 1
                return
            self.phase = 1 if self._verified_hold < carry_budget else 2
            return
        if self.sign == "PLACE_AND_RELEASE":
            self._verified_hold = 0
            self._blind_run = 0
            self.phase = 2
            return
        self._verified_hold = 0
        if not self.blind_escalate:
            self.phase = SIGN_TO_PHASE.get(self.sign, 0)
            self._blind_run = 0
            return
        self._blind_run += 1
        after = max(1, self.blind_cycle[0])
        if self._blind_run < after or self.bundle is None or len(self.bundle.phases) < 3:
            self.phase = 0
            return
        k = (self._blind_run - after) % (p1 + p2 + p0)
        phase = 1 if k < p1 else 2 if k < p1 + p2 else 0
        if (cs is not None and not cs.all_done() and phase == 2
                and not cs.at_target() and (self._blind_run - after) < (p1 + carry_max)):
            # do not release outside the target slot; keep carrying
            phase = 1
        self.phase = phase

    @torch.no_grad()
    def get_action(self, obs: dict) -> tuple[np.ndarray, dict]:
        """Run one control step; returns (raw action chunk (T,16), info dict)."""
        instruction = obs["observation.language"]
        self.resolve(instruction)

        meas_l = float(np.asarray(obs["observation.state.left_gripper"],
                                  dtype=np.float32).reshape(-1)[-1])
        meas_r = float(np.asarray(obs["observation.state.right_gripper"],
                                  dtype=np.float32).reshape(-1)[-1])
        if self.color_servo is not None:
            try:
                self.color_servo.observe(obs, self.step_count)
            except Exception:
                pass

        # --- generalized perception (scene graph, fail-open) --------------------
        if self.perception is not None:
            try:
                self.scene_graph = self.perception.observe(obs, instruction, self.step_count)
            except Exception:
                pass
        else:
            self.scene_graph = None
        if instruction != getattr(self, "_planned_instruction", None):
            try:
                self.subgoals = self.planner.parse(instruction)
            except Exception:
                self.subgoals = []
            try:
                task_name = self.bundle.task if self.bundle else None
                self.mission = compile_mission(instruction, task=task_name, subgoals=self.subgoals)
            except Exception:
                self.mission = None
            self._planned_instruction = instruction

        # --- phase sign & re-arm ------------------------------------------------
        # Place dwell: once PLACE_AND_RELEASE has held for `place_dwell_steps`
        # without a new close, re-arm Phase 0 so the next sub-pick (multi-grasp
        # tasks like StackBowls / FruitCollection) keeps executing.
        if self.sign == "PLACE_AND_RELEASE":
            self._place_dwell += 1
            if self._place_dwell >= self.place_dwell_steps:
                self.phase = 0
                self.sign = "PRE_CONTACT"
                self._place_dwell = 0
        elif self.sign == "CONTACT_VERIFIED":
            self._place_dwell = 0

        wants_vision = (
            self.bundle is not None
            and any(ph.get("uses_vision") for ph in self.bundle.manifest.get("phases", [])
                    if ph["id"] == self.phase)
        )

        model, stats, label, vocab = self._pick_model(wants_vision)

        proprio, raw_state = self._proprio(obs, stats)
        frames = self._vision_frames(
            obs,
            getattr(model, "num_cameras", 1),
            getattr(model, "image_size", 128),
        ) if wants_vision else None
        vision_used = bool(wants_vision and frames is not None)
        # Perception/tool cues from observation (vision-derived state, detections, etc.)
        perception_cues = {}
        for k in ("observation.task_state", "task_state", "subgoals", "detections", "observation.detections"):
            if k in obs and obs[k] is not None:
                perception_cues[k] = obs[k]
        # "Thinking" / deliberation: adaptive extra refinement loops on low confidence.
        extra_loops = 0
        try:
            think = os.environ.get("UNIBOT_THINKING", "1") not in ("0", "false", "False")
            conf_th = float(os.environ.get("UNIBOT_THINK_CONF", "0.35"))
            max_extra = max(0, int(os.environ.get("UNIBOT_THINK_LOOPS", "2")))
            if think and max_extra > 0:
                # quick probe via first pass confidence; may refine below
                pass
        except Exception:
            think, conf_th, max_extra = True, 0.35, 2

        # Vision is a support tool: if a vision-capable engram is selected but no
        # frames are available, the model will degrade gracefully to proprio/lang.
        lang_ids = self._language(instruction, vocab)
        chunk, conf = model(lang_ids, proprio, frames=frames)
        confidence = float(conf)
        if 'think' in locals() and think and max_extra > 0 and confidence < conf_th:
            extra_loops = max_extra
            chunk2, conf2 = model(lang_ids, proprio, frames=frames, extra_loops=extra_loops)
            c2 = float(conf2)
            # take refined output (prefer higher confidence, but keep refinement)
            chunk, confidence = chunk2, c2

        a = chunk[0].numpy()
        a = a * stats["action_std"][None] + stats["action_mean"][None]
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        vision_aim_applied = False
        adapter_applied = False
        # Runtime vision aim (phase 0): residual aim adapter (YOLO-env-safe, when box
        # available) else geometric saliency Δq from flight refs. Bounded, fail-open.
        allow_aim = (self.phase == 0) or (self.color_servo is not None and self.phase in (1, 2))
        if allow_aim and not (self.supervisor is not None and self.supervisor.intervening):
            state16 = raw_state[-1] if raw_state is not None and len(raw_state) else np.zeros(16, np.float32)
            dchunk = self._adapter_delta_chunk(obs, a, state16) if self.phase == 0 else None
            if dchunk is not None:
                a = (a + dchunk).astype(np.float32)
                adapter_applied = True
                vision_aim_applied = True
            else:
                a_before = a.copy()
                a = self._apply_vision_aim(obs, a)
                if not np.array_equal(a_before, a):
                    vision_aim_applied = True
        # Embodiment/constraint hook: apply setup-aware action bounds for the
        # current robot/task context (e.g. limited headroom/tabletop). Disabled
        # by default when no bounds are configured.
        try:
            _amin = self.setup.get("action_min")
            _amax = self.setup.get("action_max")
            if _amin is not None:
                amin = np.asarray(_amin, dtype=np.float32)
                if amin.size == a.shape[1]:
                    a = np.maximum(a, amin[None, :])
            if _amax is not None:
                amax = np.asarray(_amax, dtype=np.float32)
                if amax.size == a.shape[1]:
                    a = np.minimum(a, amax[None, :])
        except Exception:
            pass
        self._last_confidence = confidence
        scene_summary = None
        affordance_summary = None
        verify_summary = None
        bound_skill = None
        try:
            sg = self.scene_graph
            if sg is not None:
                scene_summary = {
                    "source": sg.source,
                    "confidence": sg.confidence,
                    "n_objects": len(sg.objects),
                    "targets": sg.targets,
                    "objects": [{
                        "label": o.label, "score": round(float(o.score), 3),
                        "uv": [round(o.uv[0], 3), round(o.uv[1], 3)],
                        "track_id": getattr(o, "track_id", ""),
                        "color": (o.attrs or {}).get("color_name"),
                        "brown_score": round(float((o.attrs or {}).get("brown_score", 0.0)), 3),
                    } for o in sg.objects[:8]],
                    "temporal": getattr(sg, "temporal", None),
                    "events": getattr(sg, "events", [])[-8:],
                }
                dom = (self.bundle.manifest or {}).get("dominant_hand", "right") if self.bundle else "right"
                affs = self.affordances.infer(sg, instruction, dominant_hand=dom)
                if affs:
                    a0 = affs[0]
                    affordance_summary = {"best": a0.to_dict(), "n": len(affs)}
                mem = getattr(self.perception, "memory", None) if self.perception else None
                if self.subgoals:
                    cur_goal = next((g for g in self.subgoals if g.status != "done"), self.subgoals[0])
                    vr = self.verifier.verify(cur_goal.to_dict(), sg, obs, memory=mem)
                    verify_summary = vr.to_dict()
                    if vr.status == "success":
                        cur_goal.status = "done"
                    elif vr.status == "in_progress":
                        cur_goal.status = "active"
                    try:
                        bs = self.skill_binder.bind(cur_goal.to_dict(), sg, memory=mem, verify=verify_summary)
                        bound_skill = bs.to_dict() if bs else None
                    except Exception:
                        bound_skill = None
        except Exception:
            pass
        skill_exec = None
        try:
            if hasattr(self, "skill_executor") and self.skill_executor is not None:
                skill_exec = self.skill_executor.step(bound_skill, verify=verify_summary, scene=self.scene_graph).to_dict()
        except Exception:
            skill_exec = None
        mission_summary = None
        try:
            if self.mission is not None:
                mission_summary = self.mission.to_dict()
                # keep meta compact
                for s in mission_summary.get("steps", []):
                    s.pop("preconditions", None)
                    s.pop("success", None)
        except Exception:
            mission_summary = None
        brain_meta = {
            "vision_wanted": bool(wants_vision),
            "vision_used": bool(vision_used),
            "vision_aim": bool(vision_aim_applied),
            "adapter_aim": bool(adapter_applied),
            "think_extra_loops": int(extra_loops),
            "perception_cues": sorted(perception_cues.keys()),
            "setup_loaded": bool(self.setup),
            "scene_graph": scene_summary,
            "affordance": affordance_summary,
            "verifier": verify_summary,
            "bound_skill": bound_skill,
            "skill_execution": skill_exec,
            "mission": mission_summary,
            "knowledge_bank": self.knowledge_bank.summary() if hasattr(self, "knowledge_bank") else None,
            "color_servo": self.color_servo.status() if getattr(self, "color_servo", None) is not None else None,
            "skill_contracts": [c.name for c in getattr(self.skill_library, "contracts", {}).values()][:12] if hasattr(self, "skill_library") else [],
            "planner_subgoals": [g.to_dict() for g in self.subgoals[:6]] if self.subgoals else [],
        }

        skill_hold = False
        try:
            if isinstance(skill_exec, dict):
                ctl = skill_exec.get("control") or {}
                skill_hold = bool(skill_exec.get("status") == "completed" and ctl.get("mode") == "monitor_until_condition")
        except Exception:
            skill_hold = False
        hold_arms = (
            (
                self.supervisor is not None
                and self.supervisor.intervening
                and self._frozen is not None
            )
            or (skill_hold and self._frozen is not None)
        )
        if hold_arms:
            a[:, :14] = self._frozen[:, :14]
        else:
            self._frozen = a.copy()

        left_cmd = float(a[0, 14])
        right_cmd = float(a[0, 15])
        intervened = False
        if self.supervisor is not None:
            left_cmd, right_cmd = self.supervisor.step(
                left_cmd, meas_l, right_cmd, meas_r
            )
            intervened = self.supervisor.intervening
            self.sign = self.supervisor.sign
            a[:, 14] = left_cmd
            a[:, 15] = right_cmd

        # --- ColorArrangement closed-loop placement directives ---------------
        if self.color_servo is not None:
            try:
                cs_d = self.color_servo.post_control(self.phase, left_cmd, right_cmd)
                if cs_d.get("hold"):
                    # all three blocks placed: freeze arms, keep grippers open
                    state_now = raw_state[-1] if raw_state is not None and len(raw_state) else None
                    if state_now is not None:
                        a[:, :14] = np.asarray(state_now[:14], np.float32)[None, :]
                    left_cmd = right_cmd = 4.45
                    a[:, 14] = left_cmd
                    a[:, 15] = right_cmd
                elif cs_d.get("release_arm"):
                    arm = cs_d["release_arm"]
                    if arm == "left":
                        left_cmd = 4.45
                        a[:, 14] = left_cmd
                    else:
                        right_cmd = 4.45
                        a[:, 15] = right_cmd
                force_open = cs_d.get("force_open_arm")
                if force_open == "left":
                    left_cmd = 4.45
                    a[:, 14] = left_cmd
                elif force_open == "right":
                    right_cmd = 4.45
                    a[:, 15] = right_cmd
            except Exception:
                pass

        self._apply_phase()
        self.step_count += 1
        sup = self.supervisor

        # per-task scored subgoal monitoring (blind-aware, vision-supportable)
        subgoals = None
        if self.monitor is not None:
            try:
                obs_mon = obs
                if self.color_servo is not None:
                    obs_mon = dict(obs)
                    obs_mon["task_state"] = self.color_servo.explicit_state()
                subgoals = self.monitor.update(obs_mon, {
                    "phase": self.phase,
                    "sign": self.sign,
                    "model": label,
                    "confidence": confidence,
                }, self.step_count)
            except Exception:
                subgoals = None

        # --- flight recording ---------------------------------------------------
        frame_paths = {}
        if self.recorder.enabled and self.recorder.record_images:
            self.recorder.begin_frames(self.bundle.task if self.bundle else None)
            if self.step_count % max(1, self.recorder.frame_stride) == 0:
                for cam_key in self.vision_cams:
                    if cam_key in obs:
                        p = self.recorder.save_frame(obs, cam_key)
                        if p is not None:
                            frame_paths[cam_key] = p

        self.recorder.log(
            phase=self.phase,
            sign=self.sign,
            left_cmd=left_cmd,
            left_meas=meas_l,
            right_cmd=right_cmd,
            right_meas=meas_r,
            left_width=sup.left.held_width if sup else None,
            right_width=sup.right.held_width if sup else None,
            confidence=confidence,
            model=label,
            intervened=intervened,
            frame_paths=frame_paths or None,
            state16=raw_state[-1] if 'raw_state' in dir() or raw_state is not None else None,
            action0=a[0] if a is not None and len(a) else None,
            subgoals=subgoals,
            meta=brain_meta,
        )
        info = {
            "task": self.bundle.task if self.bundle else None,
            "phase": self.phase,
            "sign": self.sign,
            "model": label,
            "confidence": confidence,
            "hold_arms": bool(hold_arms),
            "stats": stats,
            "brain": brain_meta,
        }
        if sup is not None:
            info["supervisor"] = sup.summary()
        if subgoals is not None:
            info["subgoals"] = subgoals
        return a, info

    def reset(self) -> dict:
        """Episode boundary: flush the flight recorder and clear transient state."""
        subgoals = self.monitor.summary() if self.monitor is not None else None
        flight = self.recorder.flush()
        if self.supervisor is not None:
            self.supervisor.reset()
        self.phase = 0
        self.sign = "PRE_CONTACT"
        self._blind_run = 0
        self._frozen = None
        self._last_confidence = 0.0
        self.scene_graph = None
        self.subgoals = []
        self.mission = None
        self._planned_instruction = None
        if self.perception is not None:
            try:
                self.perception.reset()
            except Exception:
                pass
        if hasattr(self, "skill_executor") and self.skill_executor is not None:
            try:
                self.skill_executor.reset()
            except Exception:
                pass
        steps = self.step_count
        if getattr(self, "color_servo", None) is not None:
            try:
                self.color_servo.reset()
            except Exception:
                pass
        # re-arm the recorder for the next episode even when the evaluator
        # repeats the same instruction (resolve() would early-return)
        self.recorder.start_episode(
            self.bundle.task if self.bundle else None, self.instruction
        )
        # re-arm monitor for next episode if same task stays loaded
        if self.monitor is not None and self.bundle is not None:
            try:
                self.monitor = TaskSubgoalMonitor.load(self.brain_dir, self.bundle.task)
            except Exception:
                self.monitor = None
        out = {
            "ok": True,
            "flight": str(flight) if flight else None,
            "task": self.bundle.task if self.bundle else None,
            "steps": steps,
        }
        if subgoals is not None:
            out["subgoals"] = subgoals
        return out

    _last_confidence: float = 0.0

    def summary(self) -> dict:
        s = {
            "task": self.bundle.task if self.bundle else None,
            "phase": self.phase,
            "sign": self.sign,
            "steps": self.step_count,
            "engram_phases_loaded": sorted(self.bundle.phases) if self.bundle else [],
            "episodes_recorded": self.recorder.episodes_written,
        }
        if self.supervisor is not None:
            s["supervisor"] = self.supervisor.summary()
        return s

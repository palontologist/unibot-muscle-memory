"""Sub-brain registry: a connectome-style map of the brain's modules.

The brain is not one blob. Following the layered organisation of nervous
systems (and the lesson of fly connectomes: many small, specialised circuits
with explicit wiring compose into behaviour), every module is registered as a
node with declared ports, a layer, whether it is learned, and how mature it is.

Layers
------
reflex          spinal cord / ganglia: fast local loops that can run without
                the cortex (gripper contact verification, future hand reflex).
muscle_memory   cerebellum / basal ganglia: learned movement primitives
                (phase engrams, aim adapter, grasp map).
cortex          association cortex / prefrontal: task resolution, planning,
                binding, verification, condition monitoring.
perception      visual cortex + memory: detection, tracking, attributes,
                scene graph, temporal memory.
body_schema     proprioception: joints, tools, limits, capabilities.

Edges are typed signals between node ports, so the registry doubles as a
connectome that can be inspected, extended, or partially re-learned without
touching the rest of the brain.

Health
------
Learned nodes carry ``collapse_check=True``: representation collapse is the
failure mode where a phase engram's hidden state degenerates toward a shared
component, making different phases produce near-identical actions (cf. SADL,
arXiv 2611.21596, which regularises encoder supply against demand). The
registry only declares the check; measurement lives in training/eval.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MAP_PATH = REPO_ROOT / "artifacts" / "unibot" / "brain" / "brain_map.json"

LAYERS = ("reflex", "muscle_memory", "cortex", "perception", "body_schema")
STATUSES = ("mature", "mvp", "planned")


@dataclass
class Port:
    name: str
    type: str
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SubBrainSpec:
    id: str
    name: str
    layer: str
    biology: str
    learned: bool
    status: str
    inputs: list[Port] = field(default_factory=list)
    outputs: list[Port] = field(default_factory=list)
    module: str = ""
    collapse_check: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["inputs"] = [p.to_dict() if isinstance(p, Port) else p for p in self.inputs]
        d["outputs"] = [p.to_dict() if isinstance(p, Port) else p for p in self.outputs]
        return d


@dataclass
class Edge:
    src: str  # "subbrain_id.port"
    dst: str  # "subbrain_id.port"
    signal: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SubBrainRegistry:
    """Graph of sub-brains (nodes) and typed signals (edges)."""

    def __init__(self):
        self.specs: dict[str, SubBrainSpec] = {}
        self.edges: list[Edge] = []

    # ------------------------------------------------------------------ build
    def add(self, spec: SubBrainSpec) -> SubBrainSpec:
        self.specs[spec.id] = spec
        return spec

    def connect(self, src: str, dst: str, signal: str) -> None:
        self.edges.append(Edge(src=src, dst=dst, signal=signal))

    # ------------------------------------------------------------------ query
    def get(self, subbrain_id: str) -> SubBrainSpec | None:
        return self.specs.get(subbrain_id)

    def by_layer(self, layer: str) -> list[SubBrainSpec]:
        return [s for s in self.specs.values() if s.layer == layer]

    def learned(self) -> list[SubBrainSpec]:
        return [s for s in self.specs.values() if s.learned]

    def planned(self) -> list[SubBrainSpec]:
        return [s for s in self.specs.values() if s.status == "planned"]

    def validate(self) -> list[str]:
        problems: list[str] = []
        for s in self.specs.values():
            if s.layer not in LAYERS:
                problems.append(f"{s.id}: unknown layer {s.layer}")
            if s.status not in STATUSES:
                problems.append(f"{s.id}: unknown status {s.status}")
            if s.learned and not s.collapse_check:
                problems.append(f"{s.id}: learned node without collapse_check")
        for e in self.edges:
            for ref in (e.src, e.dst):
                node = ref.split(".", 1)[0]
                if node not in self.specs:
                    problems.append(f"edge {e.src}->{e.dst}: unknown node {node}")
        return problems

    def summary(self) -> dict[str, Any]:
        by_layer = {l: len(self.by_layer(l)) for l in LAYERS}
        return {
            "n_nodes": len(self.specs),
            "n_edges": len(self.edges),
            "by_layer": by_layer,
            "learned": len(self.learned()),
            "planned": len(self.planned()),
            "maturity": {st: len([s for s in self.specs.values() if s.status == st]) for st in STATUSES},
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary(),
            "nodes": [s.to_dict() for s in self.specs.values()],
            "edges": [e.to_dict() for e in self.edges],
        }

    def write(self, path: str | Path | None = None) -> Path:
        p = Path(path) if path else DEFAULT_MAP_PATH
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=False))
        return p

    # ------------------------------------------------------------------ default
    @classmethod
    def default(cls) -> "SubBrainRegistry":
        reg = cls()

        def P(name: str, type_: str, desc: str = "") -> Port:
            return Port(name=name, type=type_, description=desc)

        # ---------------- perception ----------------
        reg.add(SubBrainSpec(
            "detector", "Object detector", "perception", "visual cortex (V1/V2 object selectivity)",
            learned=True, status="mvp", module="unibot.brain.perception.yolo_backend/open_vocab_backend",
            collapse_check=True,
            inputs=[P("rgb", "HxWx3 uint8"), P("prompts", "list[str]")],
            outputs=[P("detections", "list[Detection]")],
            notes="YOLO / YOLO-World; VLM only as optional timeout-guarded fallback.",
        ))
        reg.add(SubBrainSpec(
            "tracker", "Object tracker", "perception", "retinotopic persistence / visual working memory",
            learned=False, status="mvp", module="unibot.brain.perception.tracker",
            inputs=[P("detections", "list[Detection]")],
            outputs=[P("tracks", "list[Track]")],
            notes="IoU/centroid greedy matching gives stable track ids across frames.",
        ))
        reg.add(SubBrainSpec(
            "attributes", "Attribute extractor", "perception", "colour/feature selective channels",
            learned=False, status="mvp", module="unibot.brain.perception.attributes",
            inputs=[P("rgb", "HxWx3 uint8"), P("bbox", "xyxy"), P("prev_uv", "uv?")],
            outputs=[P("attrs", "dict[hsv,color,brown_score,area,motion]")],
            notes="Cheap deterministic signals; the brain composes meaning over time.",
        ))
        reg.add(SubBrainSpec(
            "scene_memory", "Temporal object memory", "perception", "hippocampal working memory",
            learned=False, status="mvp", module="unibot.brain.perception.memory",
            inputs=[P("records", "list[dict]")],
            outputs=[P("history", "ObjectMemory"), P("trends", "dict"), P("summary", "list[dict]")],
            notes="Rolling history per track: trend/stable/above_for for condition monitors.",
        ))
        reg.add(SubBrainSpec(
            "scene_graph", "Scene graph builder", "perception", "association cortex scene representation",
            learned=False, status="mvp", module="unibot.brain.perception.service",
            inputs=[P("tracks", "list[Track]"), P("attrs", "dict"), P("instruction", "str")],
            outputs=[P("objects", "list[SceneObject]"), P("relations", "list[SceneRelation]"),
                     P("targets", "dict"), P("events", "list[dict]"), P("temporal", "dict")],
            notes="Emits appeared/disappeared/color_changed/browning events.",
        ))

        # ---------------- body schema ----------------
        reg.add(SubBrainSpec(
            "capabilities", "Capability/body schema", "body_schema", "proprioception + body map",
            learned=False, status="mvp", module="unibot.brain.capabilities",
            inputs=[P("config", "json")],
            outputs=[P("tools", "dict"), P("primitives", "dict"), P("limits", "dict")],
            notes="Tools, joint limits, movement primitives/emotes, safety classes.",
        ))

        # ---------------- cortex ----------------
        reg.add(SubBrainSpec(
            "task_router", "Task router", "cortex", "prefrontal task set selection",
            learned=True, status="mature", module="unibot.brain.router",
            collapse_check=True,
            inputs=[P("instruction", "str"), P("calibration", "dict")],
            outputs=[P("task", "str"), P("bundle", "EngramBundle"), P("setup", "dict")],
            notes="Resolves instruction to one of 32 task engram folders.",
        ))
        reg.add(SubBrainSpec(
            "planner", "Instruction planner", "cortex", "language / Broca-Wernicke",
            learned=False, status="mvp", module="unibot.brain.planner",
            inputs=[P("instruction", "str")],
            outputs=[P("subgoals", "list[Subgoal]")],
            notes="Rule-based; optional VLM fallback (disabled by default).",
        ))
        reg.add(SubBrainSpec(
            "mission", "Mission compiler", "cortex", "executive control / task program",
            learned=False, status="mvp", module="unibot.brain.mission",
            inputs=[P("subgoals", "list[Subgoal]"), P("task", "str?")],
            outputs=[P("mission", "MissionProgram")],
            notes="Typed steps with preconditions, success predicates, conditions, timeouts.",
        ))
        reg.add(SubBrainSpec(
            "affordances", "Affordance engine", "cortex", "parietal action semantics",
            learned=False, status="mvp", module="unibot.brain.affordances",
            inputs=[P("scene", "SceneGraph"), P("capabilities", "dict")],
            outputs=[P("actions", "list[Affordance]")],
            notes="Maps object class to feasible/safe primitive set.",
        ))
        reg.add(SubBrainSpec(
            "condition_monitor", "Condition monitor", "cortex", "predictive coding / outcome monitoring",
            learned=False, status="mvp", module="unibot.brain.conditions",
            inputs=[P("condition", "dict"), P("memory", "ObjectMemory")],
            outputs=[P("status", "ConditionStatus")],
            notes="until_color/until_visible/until_near over temporal memory, not one frame.",
        ))
        reg.add(SubBrainSpec(
            "verifier", "Goal verifier", "cortex", "anterior cingulate / outcome evaluation",
            learned=False, status="mvp", module="unibot.brain.verifier",
            inputs=[P("goal", "dict"), P("scene", "SceneGraph"), P("memory", "ObjectMemory?")],
            outputs=[P("result", "VerificationResult")],
            notes="Condition-first, heuristic otherwise; fail-open to unknown.",
        ))
        reg.add(SubBrainSpec(
            "skill_binder", "Skill binder", "cortex", "premotor binding",
            learned=False, status="mvp", module="unibot.brain.skill_binding",
            inputs=[P("subgoal", "dict"), P("scene", "SceneGraph"), P("memory", "ObjectMemory?"), P("verify", "dict?")],
            outputs=[P("bound_skill", "BoundSkill")],
            notes="stir(tool=spatula_track, target=meat_track, condition=until_brown).",
        ))
        reg.add(SubBrainSpec(
            "skill_executor", "Skill executor", "cortex", "action selection / gating",
            learned=False, status="mvp", module="unibot.brain.skill_executor",
            inputs=[P("bound_skill", "BoundSkill"), P("verify", "dict?")],
            outputs=[P("execution", "SkillExecutionState")],
            notes="Condition-driven active control: active/completed/blocked; holds arms on completion.",
        ))
        reg.add(SubBrainSpec(
            "knowledge_bank", "Knowledge bank", "cortex", "hippocampus -> cortex consolidation",
            learned=False, status="mvp", module="unibot.brain.knowledge_bank",
            inputs=[P("outcome", "success/fail + anchor"), P("signature", "labels/verbs/conditions"),
                    P("signals", "novelty/competence/entropy")],
            outputs=[P("retrieval", "list[KnowledgeEntry]"), P("growth", "bool"),
                     P("summary", "dict[kind,state,bytes]")],
            notes="Grows on novelty, consolidates on verified success + replay anchors, "
                  "protects consolidated skills, prunes/merges low-utility ones (JSON-backed).",
        ))
        reg.add(SubBrainSpec(
            "vlm_fallback", "VLM fallback", "cortex", "deliberate reasoning (slow)",
            learned=True, status="planned", module="unibot.brain.vlm_fallback",
            collapse_check=True,
            inputs=[P("instruction", "str"), P("scene", "dict")],
            outputs=[P("subgoals", "list?"), P("verdict", "dict?")],
            notes="Optional, disabled by default, strict timeout; never in the fast loop.",
        ))

        # ---------------- muscle memory ----------------
        reg.add(SubBrainSpec(
            "phase_engrams", "Phase engrams", "muscle_memory", "cerebellum / motor cortex",
            learned=True, status="mature", module="unibot.brain.train_engrams",
            collapse_check=True,
            inputs=[P("proprio", "tensor"), P("language", "tokens"), P("vision", "tokens?"), P("phase", "int")],
            outputs=[P("action_chunk", "Tx16")],
            notes="Per-task phase0_approach / phase1_grasp_and_lift / phase2_place_and_release (~334 KB each).",
        ))
        reg.add(SubBrainSpec(
            "aim_adapter", "Residual aim adapter", "muscle_memory", "visuomotor adaptation",
            learned=True, status="mvp", module="unibot.brain.aim_adapter",
            collapse_check=True,
            inputs=[P("box_features", "5"), P("crop_embedding", "32"), P("state_now", "16"), P("base_chunk", "8x16")],
            outputs=[P("delta_chunk", "8x16")],
            notes="Bounded residual correction of phase-0 aim; fail-open to zero delta.",
        ))
        reg.add(SubBrainSpec(
            "grasp_map", "Grasp-aim map", "muscle_memory", "visuomotor grasp memory",
            learned=True, status="mvp", module="unibot.brain.grasp_map",
            collapse_check=True,
            inputs=[P("box", "uvwh"), P("state_now", "16")],
            outputs=[P("grasp_joints", "16")],
            notes="Ridge map box -> grasp posture; compared against constant-aim baseline.",
        ))

        # ---------------- reflex ----------------
        reg.add(SubBrainSpec(
            "contact_classifier", "Gripper contact classifier", "reflex", "mechanoreceptor afferents",
            learned=False, status="mature", module="unibot.brain.contact",
            inputs=[P("width", "float"), P("calibration", "dict")],
            outputs=[P("state", "GripperContact")],
            notes="handle/body/empty classification from stalled width.",
        ))
        reg.add(SubBrainSpec(
            "gripper_supervisor", "Gripper supervisor", "reflex", "spinal grasp reflex",
            learned=False, status="mature", module="unibot.brain.skills",
            inputs=[P("cmd_l", "float"), P("meas_l", "float"), P("cmd_r", "float"), P("meas_r", "float")],
            outputs=[P("cmd_l", "float"), P("cmd_r", "float"), P("sign", "str"), P("intervening", "bool")],
            notes="Approach/close/verify/retry; keeps Phase 0 when the grasp is not real.",
        ))
        reg.add(SubBrainSpec(
            "hand_reflex", "Hand sub-brain", "reflex", "spinal hand circuits + cerebellum",
            learned=True, status="planned", module="(future) unibot.brain.hand_reflex",
            collapse_check=True,
            inputs=[P("target_pose", "6d"), P("tactile", "array"), P("width", "float"), P("crop", "HxWx3")],
            outputs=[P("finger_cmds", "array"), P("slip", "float")],
            notes="Next: owns last joints; gripper supervisor is ~80% of it.",
        ))
        reg.add(SubBrainSpec(
            "balance_stabilizer", "Balance stabilizer", "reflex", "vestibulospinal / cerebellar",
            learned=True, status="planned", module="(future) unibot.brain.balance",
            collapse_check=True,
            inputs=[P("imu", "array"), P("cmd", "joint_targets")],
            outputs=[P("correction", "joint_delta")],
            notes="Only needed once the base is not fixed/tabletop.",
        ))
        reg.add(SubBrainSpec(
            "active_gaze", "Active gaze", "reflex", "superior colliculus / gaze control",
            learned=True, status="planned", module="(future) unibot.brain.gaze",
            collapse_check=True,
            inputs=[P("scene", "SceneGraph"), P("task", "str")],
            outputs=[P("head_target", "pan/tilt")],
            notes="Feeds the detector; matches active-perception work (e.g. Active Spatial Brain).",
        ))

        # ---------------- wiring ----------------
        reg.connect("detector.detections", "tracker.detections", "detections")
        reg.connect("tracker.tracks", "attributes.bbox", "track boxes")
        reg.connect("attributes.attrs", "scene_memory.records", "attributes")
        reg.connect("tracker.tracks", "scene_graph.tracks", "tracks")
        reg.connect("attributes.attrs", "scene_graph.attrs", "attributes")
        reg.connect("scene_memory.history", "condition_monitor.memory", "history")
        reg.connect("scene_memory.history", "verifier.memory", "history")
        reg.connect("scene_graph.targets", "skill_binder.scene", "target ids")
        reg.connect("scene_memory.summary", "skill_binder.memory", "track summary")
        reg.connect("condition_monitor.status", "verifier.condition", "condition status")
        reg.connect("verifier.result", "skill_binder.verify", "verification")
        reg.connect("planner.subgoals", "mission.subgoals", "subgoals")
        reg.connect("mission.mission", "skill_binder.subgoal", "current step")
        reg.connect("skill_binder.bound_skill", "skill_executor.bound_skill", "bound intent")
        reg.connect("verifier.result", "skill_executor.verify", "verification")
        reg.connect("capabilities.primitives", "skill_binder.params", "tool/limits")
        reg.connect("capabilities.primitives", "affordances.capabilities", "tool/limits")
        reg.connect("affordances.actions", "skill_binder.params", "ranked actions")
        reg.connect("task_router.task", "phase_engrams.phase", "phase context")
        reg.connect("skill_executor.execution", "phase_engrams.phase", "control intent")
        reg.connect("phase_engrams.action_chunk", "gripper_supervisor.cmd", "gripper cmds")
        reg.connect("contact_classifier.state", "gripper_supervisor.calibration", "contact state")
        reg.connect("gripper_supervisor.sign", "phase_engrams.phase", "phase sign")
        reg.connect("gripper_supervisor.intervening", "skill_executor.verify", "hold flag")
        reg.connect("aim_adapter.delta_chunk", "phase_engrams.vision", "aim residual")
        reg.connect("grasp_map.grasp_joints", "phase_engrams.vision", "grasp aim")
        reg.connect("verifier.result", "knowledge_bank.outcome", "verified outcome")
        reg.connect("skill_executor.execution", "knowledge_bank.outcome", "execution outcome")
        reg.connect("scene_graph.targets", "knowledge_bank.signature", "object signature")
        reg.connect("planner.subgoals", "knowledge_bank.signature", "verb/condition signature")
        reg.connect("knowledge_bank.retrieval", "skill_binder.params", "reuse prior skill")
        reg.connect("knowledge_bank.retrieval", "planner.subgoals", "reuse prior program")
        reg.connect("knowledge_bank.growth", "skill_binder.params", "allocate or absorb")
        reg.connect("vlm_fallback.subgoals", "planner.subgoals", "slow plan (optional)")
        reg.connect("vlm_fallback.verdict", "verifier.result", "slow verdict (optional)")
        reg.connect("hand_reflex.finger_cmds", "gripper_supervisor.cmd", "finger cmds (planned)")
        reg.connect("active_gaze.head_target", "detector.rgb", "viewpoint (planned)")
        reg.connect("balance_stabilizer.correction", "phase_engrams.action_chunk", "balance (planned)")

        return reg


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect or export the sub-brain connectome")
    ap.add_argument("--write", nargs="?", const=str(DEFAULT_MAP_PATH), default=None,
                    help="write brain_map.json (default path if no value)")
    ap.add_argument("--layer", choices=LAYERS, help="print nodes of one layer")
    ap.add_argument("--summary", action="store_true", help="print the summary only")
    args = ap.parse_args()

    reg = SubBrainRegistry.default()
    problems = reg.validate()
    if problems:
        for p in problems:
            print("WARN", p)

    if args.write:
        out = reg.write(args.write)
        print(f"wrote {out}")
    if args.layer:
        for s in reg.by_layer(args.layer):
            print(f"{s.id:20s} {s.status:8s} learned={s.learned}  {s.name}")
    elif args.summary or not args.write:
        print(json.dumps(reg.summary(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

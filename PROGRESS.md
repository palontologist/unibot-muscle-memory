# found 34 — Muscle Memory progress

> Last updated: 2026-12-22
> Hugging Face release: https://huggingface.co/palontologist/found34-muscle-memory
> Model card + weights: `README.md` at the root of the HF repo

## Where the project is now

Since the initial UniBot-V1 submission (`muscle-memory-17t`, proprio-only 17/32 tasks, in `policy/`, `checkpoints/`, `MODEL.md`), the stack has become a 32-task **Brain Router** with vision phase engrams, an explicit grasp supervisor, and a closed-loop visual reflex layer for ColorArrangement.

| Layer | State (2026-12-22) |
|---|---|
| Task coverage | 32/32 task bundles under `artifacts/unibot/brain/tasks/` |
| Engrams | 3 phases per task (`phase0_approach`, `phase1_grasp_and_lift`, `phase2_place_and_release`); vision patch encoder on retrained bundles (128px phase-0, 96px phase-1/2) |
| Runtime | `python/unibot/serve_brain.py` — websocket policy server, joint control, action chunk 8, CPU-resident |
| Supervision | Bimanual gripper contact/width supervisor with blind-escalation fallback, verified-carry release budget |
| Closed loop | HSV colour servo for T06 ColorArrangement: red→rightmost, green→middle, yellow→leftmost; occlusion velocity-coasting; workspace-calibrated slots; release/regrasp/drift gating; explicit visual subgoals |
| Scoring honesty | ColorArrangement uses `explicit_only` visual stage confirmation instead of cycle-count heuristic |

## 2026-12-22 — live T06 ColorArrangement single-task slot

Ran a live single-task debug slot on the real G1 evaluator (`T06`, 100 pts: red rightmost 30, green middle 30, yellow leftmost 40). Evidence: `results/` (filmstrip, 8 fps episode video, per-step flight JSONL) and `docs/`.

**Four bugs found and fixed during/after the slot:**
1. **Inert grasp supervisor** — `close_cmd_max=0.5` while policy gripper commands span 1.15–4.75 → `closing` never fired, `CONTACT_VERIFIED` never appeared, phases advanced only on blind timers (but the first run's heuristic still reported 100/100).
2. **No grounding/closed-loop placement** — one shared phase engram triple for all 3 colours; green was carried to the leftmost side, yellow untouched. Added `python/unibot/brain/color_servo.py`.
3. **Contact detector ignored `gap_on`** and had a 2.0 stall ceiling; recovery/approach command used `close_cmd_max+0.06` (~0.56) instead of open (~4.4).
4. **Monitor false positives** — cycle-release heuristic replaced by visual slot verification for T06.

**Visual-gated live scores after fixes (7 long episodes):**
- 100/100 in 2 runs (red rightmost + green middle + yellow leftmost confirmed)
- 60/100 in 4 runs (red + green placed, yellow settling/occluded)
- 30/100 in 1 run
- Last full episode: 60/100 (red ✓, green ✓, yellow in progress)

## 2026-12-22 — 32-task supervisor audit

`scripts/audit_supervisor.py` replayed every saved flight record through the supervisor (`docs/supervisor-audit-20261222.md`):

- **10 tasks** never saw a close command (supervisor inert): DisconnectEthernet, HangCup, OrganizeStationery, PaperCupStacking, PlacePhotoFrame, PlugCharger, PlugInEthernet, PourOutMedicine, StoreEarphones, SyringeWaterTransfer
- **3 tasks** saw closes but verified 0 holds: ArrangeTestTubes, PackDoll, PickOutBatteries
- **6 tasks** with held-width vs measured-width scale mismatch: ConveyorSorting, DisconnectEthernet, HangCup, PickOutBatteries, PlugInEthernet, SyringeWaterTransfer
- **9 tasks** with percentile-split phase labels (need contact-event re-segmentation): ArrangeTestTubes 99.9%, PaperCupStacking 99.8%, PourOutMedicine 99.8%, SpellRobot 95.8%, ColorArrangement 95.2%, FruitSorting 94.4%, PlacePhotoFrame 94.1%, StoreEarphones 65.2%, ConveyorSorting 63.4%, PlugCharger 55.2%
- **13 tasks** still on blind (non-vision) phase-1/2 engrams

Applied across all 32 tasks: `close_cmd_max` from 2-means split of observed commands, task `open_cmd`, `verified_frames=6`, `gap_on=0.15`, `max_stall_width=4.8`, width gate disabled pending recalibration. Rollback backup: `artifacts/unibot/logs/calibration.pre_audit_20261222.json` (in the private working repo; released `calibration.json` is the updated one).

## What is released here and on Hugging Face

This repository now mirrors the released runtime alongside the legacy `policy/` 17t submission:
- `python/unibot/` — BrainRouter, engrams, supervisor, colour servo, training + serving code
- `artifacts/unibot/brain/` — 32 task bundles, calibration, router index, flight calibration
- `artifacts/unibot/muscle_memory_challenge.pt` — fallback pooled policy
- `scripts/` — audit, colour detector, monitor, live video/archive tools
- `docs/supervisor-audit-20261222.md` — 32-task audit
- `results/` — T06 live capture evidence
- HF model repo (same runtime + weights + model card): https://huggingface.co/palontologist/found34-muscle-memory (mirror: https://huggingface.co/21givenchy/found34-muscle-memory)
- HF live-flight dataset (31 episodes, frames + telemetry + MCAP + tools): https://huggingface.co/datasets/palontologist/found34-unibot-live-flights (mirror: https://huggingface.co/datasets/21givenchy/found34-unibot-live-flights)

## New project: found34-assembly (contact-verified connector insertion)

Solo high-value task experiment: existing PlugInEthernet/DisconnectEthernet engrams + deterministic contact/seated reflex (force/current signatures) for connector insertion. Repo: https://github.com/palontologist/found34-assembly — includes seated detector state machine, primitive graph, 2-week bench plan and metrics.

## New project: found34-signs (SpeechSign → Muscle Memory → Robot)

Real-world test of the found 34 instinct layer: speech → sign-language pose (sign-mt `.pose`: body + both hands, 25 fps) → G1 upper-body joint engrams → robot. Repo: https://github.com/palontologist/found34-signs. See its README/docs for pipeline, constraints (1-DOF grippers, no non-manual markers), and roadmap.

## Next (highest leverage toward the 32-task score)

1. Retrain the percentile-labelled tasks with real contact-event segmentation; more epochs + ≥128px vision for phase 1/2.
2. Give the remaining blind phase-1/2 tasks vision engrams.
3. Generalize the closed-loop visual grounding/servo beyond ColorArrangement (task-agnostic object/target detection + release/placement verification).
4. Local closed-loop replay evaluator over archived flights before spending live slots.
5. **Data diversity:** [HubEgo-100K](https://arxiv.org/abs/2611.21938) (Amirian et al., 2026; [`HubLabs/HubEgo-100K`](https://huggingface.co/datasets/HubLabs/HubEgo-100K), CC BY 4.0) — 10,124 h egocentric video + 100 Hz IMU across 15,548 environments in LeRobot/MCAP — shows imitation generalization scales with environment/object diversity more than demos per environment. Candidate source for visual/representation pretraining and diversity augmentation around the tiny reflex layer.

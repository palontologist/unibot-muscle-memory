# UniBot-V1 — the Muscle Memory layer

Submission pipeline for the [Unitree UniBot World Challenge](https://unibot.unitree.com)
(32 real tabletop manipulation tasks — grasping, placement, bimanual — evaluated
on real G1+Dex1 robots through an observation→action websocket API).

This is the `LoopedInstinctModel` thesis moved from tool-routing to actuation:
one transformer block looped N times, ~0.8M parameters, CPU inference at
**~15 ms per action chunk**. Small and flat-latency is not just philosophical —
the evaluation harness (§6 of the submission spec) logs per-step latency and
action anomaly statistics alongside the success score.

## Layout

```
python/unibot/
  muscle_memory.py       looped-transformer motor policy: [ACT][LANG][PROPRIO(+VISION)]
                         -> action chunk (8,16) + confidence gate
  dataset.py             LeRobot v3.0 parquet -> episode-windowed BC samples,
                         z-scored with the dataset's own stats.json
  train.py               BC trainer (CPU ~1100 samples/s, oneCycle, huber + gate loss)
  submission_policy.py   UniBot interface adapter (metadata / get_action / reset)
  serve.py               one process per robot port (template Approach 1)
data/unibot/             downloaded datasets (gitignored)
artifacts/unibot/        checkpoints (gitignored)
third_party/unibot_submission/  official template + validator (gitignored)
```

## Action/state layout (16-dim, G1+Dex1)

`[left_arm(7), right_arm(7), left_gripper, right_gripper]` — slices 1:1 into
the challenge's `action.left_arm / action.right_arm / action.*_gripper`;
`action.pivot` is emitted as zeros (neutral waist target).

## Commands

```bash
VENV=../.venv/bin/python

# 1. data (pilot: dual-arm diverse-manipulation set, ~73MB, proprio only)
curl -sfL https://huggingface.co/datasets/unitreerobotics/G1_Dex1_DiverseManip_DualArm_128x128/resolve/main/data/chunk-000/file-000.parquet \
  --create-dirs -o ../data/unibot/diversemamanual_dual128/data/chunk-000/file-000.parquet
# plus meta/info.json meta/stats.json meta/tasks.parquet meta/episodes/chunk-000/file-000.parquet

# 2. train behavior cloning (~7 min/epoch CPU)
$VENV -m unibot.train --epochs 3

# 3. local self-test of the interface
UNIBOT_SUBMISSION_TOKEN=dev-token $VENV -m unibot.submission_policy

# 4. loopback against the official evaluator validator
cd ../third_party/unibot_submission
(UNIBOT_SUBMISSION_TOKEN=dev-token PYTHONPATH=../../python ../../.venv/bin/python -m unibot.serve 8765 &)
UNIBOT_SUBMISSION_TOKEN=dev-token ../../.venv/bin/python example/run_client.py
```

## Status

- [x] Submission interface wired, passes `run_client.py` validation (joint space)
- [x] Proprio+language muscle memory trained on DiverseManip dual-arm (525 eps)
- [ ] Vision branch (patch tokens already in `muscle_memory.py`, needs video decode + `use_vision=True`)
- [ ] Multi-task: train on all 32 challenge tasks (hash-vocab language conditioning is in place)
- [ ] `ee` control space (needs FK on the G1 URDF)
- [ ] Confidence-gated replanning at inference (execute k < chunk steps when gate is low)
- [ ] Registration with the organizers (email for account + submission token)

## Notes

- Language is tokenized by deterministic blake2b word-hashing into a 4096
  vocab — no tokenizer dependency on the robot side.
- `obs_delta_indices` declares only the 5 keys the model consumes: less
  network traffic per step than the reference stub.
- Pilot policy is proprio-only: it reproduces demo trajectory fragments for a
  fixed object layout, i.e. it proves the reflex *substrate*. Object-relative
  generalization (the actual challenge) needs the vision branch on.

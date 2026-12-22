"""UniBot-V1 challenge integration: the Muscle Memory layer for babyllm.

Pipeline:
    dataset.py      -> LeRobot v3.0 (parquet) -> (proprio, language) -> action chunks
    muscle_memory.py -> LoopedInstinctModel philosophy applied to actuation
    train.py        -> behavior cloning on demo episodes
    submission_policy.py -> UniBot `metadata / get_action / reset` interface
"""

"""
Checkpoint manager for Phase 5 pipeline.
Records completed stages so re-runs skip already-finished work.
"""
import json
from pathlib import Path

CHECKPOINT_FILE = Path("data/cleaned_workspace/reports/checkpoint.json")


def load_checkpoint() -> dict:
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"completed_stages": [], "completed_datasets": {}}


def save_checkpoint(state: dict):
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def stage_done(state: dict, stage: str) -> bool:
    return stage in state.get("completed_stages", [])


def mark_stage_done(state: dict, stage: str):
    if stage not in state["completed_stages"]:
        state["completed_stages"].append(stage)
    save_checkpoint(state)


def dataset_done(state: dict, stage: str, ds_id: str) -> bool:
    return ds_id in state.get("completed_datasets", {}).get(stage, [])


def mark_dataset_done(state: dict, stage: str, ds_id: str):
    state.setdefault("completed_datasets", {}).setdefault(stage, [])
    if ds_id not in state["completed_datasets"][stage]:
        state["completed_datasets"][stage].append(ds_id)
    save_checkpoint(state)

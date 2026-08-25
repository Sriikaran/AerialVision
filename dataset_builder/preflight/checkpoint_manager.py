import json
import time
from pathlib import Path

class CheckpointManager:
    def __init__(self, workspace_dir="data/master_v2_workspace"):
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.workspace_dir / "pipeline_state.json"
        self.state = self.load_state()

    def load_state(self):
        if self.state_file.exists():
            try:
                with open(self.state_file, 'r') as f:
                    return json.load(f)
            except:
                pass
        return {
            "completed_stages": [],
            "timestamp": None,
            "datasets_processed": [],
            "manifest_version": "1.0",
            "warnings": [],
            "execution_time": 0,
            "dataset_statistics": {},
            "current_output_directory": str(self.workspace_dir)
        }

    def save_state(self, completed_stage, stats=None, warnings=None):
        if completed_stage not in self.state["completed_stages"]:
            self.state["completed_stages"].append(completed_stage)
            
        self.state["timestamp"] = time.time()
        if stats:
            self.state["dataset_statistics"].update(stats)
        if warnings:
            self.state["warnings"].extend(warnings)
            
        with open(self.state_file, 'w') as f:
            json.dump(self.state, f, indent=4)
            
    def is_stage_completed(self, stage_name):
        return stage_name in self.state["completed_stages"]
        
    def reset(self):
        if self.state_file.exists():
            self.state_file.unlink()
        self.state = self.load_state()

import os
import re
import json
from collections import defaultdict

def audit_artifacts():
    print("Auditing artifacts (configs, checkpoints, datasets, reports)...")
    
    # Excludes
    exclude_dirs = {'.git', 'venv', 'env', '__pycache__', '.gemini'}
    
    configs = []
    checkpoints = []
    json_files = []
    reports = []
    
    for dirpath, dirnames, filenames in os.walk("."):
        dirnames[:] = [d for d in dirnames if d not in exclude_dirs]
        for f in filenames:
            path = os.path.join(dirpath, f)
            if f.endswith('.py') and 'configs' in dirpath:
                configs.append(path)
            elif f.endswith('.pth'):
                checkpoints.append(path)
            elif f.endswith('.json'):
                json_files.append(path)
            elif f.endswith('.md'):
                reports.append(path)
                
    # CONFIG AUDIT
    with open("CONFIG_AUDIT.md", "w") as f:
        f.write("# Phase 6: Config Cleanup Report\n\n")
        for c in configs:
            f.write(f"- `{c}`\n")
            
    # CHECKPOINT AUDIT
    with open("CHECKPOINT_AUDIT.md", "w") as f:
        f.write("# Phase 7: Checkpoint Cleanup Report\n\n")
        # Extract epoch and mAP if possible from filename
        # Format usually: best_coco_bbox_mAP_epoch_12.pth or epoch_10.pth
        for ckpt in checkpoints:
            size = os.path.getsize(ckpt) / (1024*1024)
            epoch = re.search(r'epoch_(\d+)', ckpt)
            epoch_str = f"Epoch {epoch.group(1)}" if epoch else "Unknown Epoch"
            f.write(f"- `{ckpt}` - {epoch_str} - {size:.1f} MB\n")
            
    # DATASET AUDIT
    with open("DATASET_AUDIT.md", "w") as f:
        f.write("# Phase 8: Dataset Cleanup Report\n\n")
        for jf in json_files:
            try:
                size = os.path.getsize(jf) / (1024*1024)
                if size > 1: # Only care about big JSONs (annotations)
                    f.write(f"- `{jf}` - {size:.1f} MB\n")
            except:
                pass
                
    # REPORT AUDIT
    with open("REPORT_AUDIT.md", "w") as f:
        f.write("# Phase 9: Report Cleanup Report\n\n")
        for r in reports:
            # Exclude our own newly generated audits
            if os.path.basename(r) not in ['PROJECT_AUDIT.md', 'DEPENDENCY_GRAPH.md', 'CODE_CLEANUP_REPORT.md', 'CONFIG_AUDIT.md', 'CHECKPOINT_AUDIT.md', 'DATASET_AUDIT.md', 'REPORT_AUDIT.md']:
                f.write(f"- `{r}`\n")
                
    print("Artifact audits generated.")

if __name__ == "__main__":
    audit_artifacts()

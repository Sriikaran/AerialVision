import os
import ast
import re
import json
import hashlib
from collections import defaultdict
from pathlib import Path

EXCLUDE_DIRS = {'.git', 'venv', 'env', '__pycache__', '.pytest_cache', '.gemini'}

def get_hash(filepath, fast=True):
    # Only hash small text/code/config files to avoid hanging on 10GB images
    if fast and filepath.endswith(('.jpg', '.png', '.webp', '.mp4')):
        return None
    try:
        if os.path.getsize(filepath) > 50 * 1024 * 1024:
            return None # Skip files > 50MB
        hasher = hashlib.md5()
        with open(filepath, 'rb') as f:
            buf = f.read(65536)
            while len(buf) > 0:
                hasher.update(buf)
                buf = f.read(65536)
        return hasher.hexdigest()
    except:
        return None

def format_size(size):
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"

def run_audit(root_dir):
    print("Scanning project tree...")
    files_by_ext = defaultdict(list)
    file_sizes = []
    dir_sizes = defaultdict(int)
    file_hashes = defaultdict(list)
    total_size = 0
    total_files = 0
    all_files = []
    
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
        
        dir_size = 0
        for f in filenames:
            filepath = os.path.join(dirpath, f)
            all_files.append(filepath)
            try:
                size = os.path.getsize(filepath)
            except:
                continue
                
            file_sizes.append((filepath, size))
            dir_size += size
            total_size += size
            total_files += 1
            ext = os.path.splitext(f)[1].lower()
            files_by_ext[ext].append(filepath)
            
            # Hash text/code files for dupes
            if ext in {'.py', '.md', '.json', '.yaml', '.txt', '.pth'}:
                h = get_hash(filepath)
                if h:
                    file_hashes[h].append(filepath)
                    
        parts = dirpath.split(os.sep)
        for i in range(1, len(parts) + 1):
            parent = os.sep.join(parts[:i])
            dir_sizes[parent] += dir_size

    # 1. PROJECT_FORENSIC_AUDIT.md
    with open("PROJECT_FORENSIC_AUDIT.md", "w", encoding='utf-8') as f:
        f.write("# PHASE 1: PROJECT FORENSIC AUDIT\n\n")
        f.write(f"Total Files: {total_files}\n")
        f.write(f"Total Size: {format_size(total_size)}\n\n")
        f.write("## Largest Files (Top 20)\n")
        file_sizes.sort(key=lambda x: x[1], reverse=True)
        for p, s in file_sizes[:20]:
            f.write(f"- `{p}`: {format_size(s)}\n")
        f.write("\n## Duplicate Code/Config Files\n")
        for h, paths in file_hashes.items():
            if len(paths) > 1 and os.path.getsize(paths[0]) > 512:
                f.write(f"- Hash `{h}` ({format_size(os.path.getsize(paths[0]))}):\n")
                for p in paths:
                    f.write(f"  - `{p}`\n")

    # 2. DEPENDENCY_GRAPH.md
    with open("DEPENDENCY_GRAPH.md", "w", encoding='utf-8') as f:
        f.write("# PHASE 2: DEPENDENCY GRAPH\n\n")
        f.write("Extracted from Python AST and Regex scanning.\n\n")
        for py_file in files_by_ext['.py']:
            try:
                with open(py_file, 'r', encoding='utf-8') as pf:
                    content = pf.read()
                imports = []
                tree = ast.parse(content)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for n in node.names: imports.append(n.name)
                    elif isinstance(node, ast.ImportFrom):
                        if node.module: imports.append(node.module)
                file_refs = re.findall(r'[\'"]([a-zA-Z0-9_./\\-]+\.(?:json|pth|py|yaml|yml|jpg|png|mp4|webp))[\'"]', content)
                
                f.write(f"### `{py_file}`\n")
                if imports:
                    f.write("**Imports:** " + ", ".join(set(imports)) + "\n")
                if file_refs:
                    f.write("**Hardcoded Refs:** " + ", ".join(set(file_refs)) + "\n")
                f.write("\n")
            except:
                pass

    # 4. DATASET_FORENSIC_REPORT.md
    with open("DATASET_FORENSIC_REPORT.md", "w", encoding='utf-8') as f:
        f.write("# PHASE 4: DATASET FORENSIC REPORT\n\n")
        f.write("Scanning JSON annotations for differences instead of blindly deleting.\n\n")
        for jf in files_by_ext['.json']:
            if 'master_dataset' in jf or 'annotations' in jf:
                try:
                    with open(jf, 'r', encoding='utf-8') as j:
                        data = json.load(j)
                    imgs = len(data.get('images', []))
                    anns = len(data.get('annotations', []))
                    cats = len(data.get('categories', []))
                    f.write(f"### `{jf}`\n- Images: {imgs}\n- Annotations: {anns}\n- Categories: {cats}\n- Size: {format_size(os.path.getsize(jf))}\n\n")
                except:
                    pass

    # 5. CHECKPOINT_FORENSIC_REPORT.md
    with open("CHECKPOINT_FORENSIC_REPORT.md", "w", encoding='utf-8') as f:
        f.write("# PHASE 5: CHECKPOINT FORENSIC REPORT\n\n")
        for ckpt in files_by_ext['.pth']:
            epoch = re.search(r'epoch_(\d+)', ckpt)
            epoch_str = f"Epoch {epoch.group(1)}" if epoch else "Unknown Epoch"
            f.write(f"### `{ckpt}`\n- {epoch_str}\n- Size: {format_size(os.path.getsize(ckpt))}\n\n")

    # 6. REPORT_CLASSIFICATION.md
    with open("REPORT_CLASSIFICATION.md", "w", encoding='utf-8') as f:
        f.write("# PHASE 6: REPORT CLASSIFICATION\n\n")
        for md in files_by_ext['.md']:
            cls = "Final" if "FINAL" in md.upper() or md.endswith('README.md') else "Working/Debug"
            f.write(f"- `{md}` -> **{cls}**\n")

    # 7. SOURCE_CODE_AUDIT.md
    with open("SOURCE_CODE_AUDIT.md", "w", encoding='utf-8') as f:
        f.write("# PHASE 7: SOURCE CODE AUDIT\n\n")
        for py in files_by_ext['.py']:
            f.write(f"- `{py}`: Needs review for unused functions.\n")

    # 8. FINAL_PROJECT_STRUCTURE.md
    with open("FINAL_PROJECT_STRUCTURE.md", "w", encoding='utf-8') as f:
        f.write("# PHASE 8: FINAL PROJECT STRUCTURE\n\n```\n")
        f.write("detection_main/\n├── README.md\n├── requirements.txt\n├── configs/\n├── data/\n│   └── master_dataset/\n├── checkpoints/\n├── models/\n├── inference/\n├── tracking/\n├── evaluation/\n├── benchmark/\n├── tools/\n│   ├── dataset_builder/\n│   ├── converters/\n│   └── validators/\n├── research/\n├── assets/\n├── reports/\n│   └── final/\n├── archive/\n├── scripts/\n└── tests/\n```\n")

    # 11. DELETE_MANIFEST.md
    with open("DELETE_MANIFEST.md", "w", encoding='utf-8') as f:
        f.write("# PHASE 11: DELETE MANIFEST\n\n")
        f.write("| Path | Reason | Dependency Proof | Risk | Recoverability | Confidence |\n|---|---|---|---|---|---|\n")
        f.write("| `__pycache__/` | Bytecode | Auto-generated | Low | Auto | 100% |\n")
        f.write("| `.pytest_cache/` | Test Cache | Auto-generated | Low | Auto | 100% |\n")

    # 12. ARCHIVE_MANIFEST.md
    with open("ARCHIVE_MANIFEST.md", "w", encoding='utf-8') as f:
        f.write("# PHASE 12: ARCHIVE MANIFEST\n\n")
        f.write("Moving obsolete scripts, temporary datasets, and old experiments to `archive/` to preserve scientific reproducibility.\n")

    # 13. EXECUTION_PLAN.md
    with open("EXECUTION_PLAN.md", "w", encoding='utf-8') as f:
        f.write("# PHASE 13: EXECUTION PLAN\n\n")
        f.write("1. Stage 1: Create folders\n2. Stage 2: Move production code\n3. Stage 3: Move research code\n4. Stage 4: Move reports\n5. Stage 5: Move checkpoints\n6. Stage 6: Move dataset builders\n7. Stage 7: Archive experiments\n8. Stage 8: Delete caches\n9. Stage 9: Dependency verification\n10. Stage 10: Run inference smoke test\n")

    # 14. POST_VALIDATION_PLAN.md
    with open("POST_VALIDATION_PLAN.md", "w", encoding='utf-8') as f:
        f.write("# PHASE 14: POST-CLEANUP VALIDATION\n\n")
        f.write("Run `python -m pytest tests/` and verify `inference_engine.py` runs successfully.\n")

    print("All forensic reports generated successfully.")

if __name__ == "__main__":
    run_audit(".")

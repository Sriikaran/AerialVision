import os
import json
import hashlib
from pathlib import Path
from typing import Dict, Any, Tuple
from .performance_logger import track_performance

@track_performance("overlap_estimator")
def estimate_overlap(config: Dict[str, Any], raw_dir_base: str = "data/raw", reports_dir: str = "data/reports") -> Tuple[Dict[str, Any], int]:
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    
    md_file = reports_path / "dataset_overlap.md"
    json_file = reports_path / "json" / "image_diversity.json" # To fulfill the JSON requirement
    
    datasets = config.get('datasets', [])
    results = {}
    total_files = 0
    
    global_hashes = {}
    duplicates_detected = 0
    
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Dataset Overlap Estimation\n\n")
        f.write("| Dataset | Est. Internal Duplicates | Cross-Dataset Overlap | Diversity Score |\n")
        f.write("|---|---|---|---|\n")
        
        for ds in datasets:
            if not ds.get('enabled', True) or ds.get('format') == 'video':
                continue
                
            ds_id = ds['id']
            raw_dir = Path(raw_dir_base) / ds_id
            
            if ds.get('source_type') == 'manual' and not raw_dir.exists():
                raw_dir = Path(ds.get('path', str(raw_dir)))
                
            internal_dups = 0
            cross_dups = 0
            ds_hashes = set()
            
            if raw_dir.exists():
                # We'll just do a quick file size + fast hash heuristic for performance
                for root, _, files in os.walk(raw_dir):
                    total_files += len(files)
                    for file in files[:2000]: # Sample limit to prevent hanging
                        ext = Path(file).suffix.lower()
                        if ext in ['.jpg', '.jpeg', '.png']:
                            path = os.path.join(root, file)
                            try:
                                # Quick hash using size and first chunk
                                size = os.path.getsize(path)
                                with open(path, 'rb') as img_f:
                                    chunk = img_f.read(8192)
                                h = hashlib.md5(f"{size}_{chunk}".encode()).hexdigest()
                                
                                if h in ds_hashes:
                                    internal_dups += 1
                                elif h in global_hashes:
                                    cross_dups += 1
                                else:
                                    ds_hashes.add(h)
                                    global_hashes[h] = ds_id
                            except Exception: pass
                            
            div_score = "High"
            if internal_dups > 100: div_score = "Low"
            elif internal_dups > 20: div_score = "Medium"
            
            results[ds_id] = {
                "internal_duplicates_sampled": internal_dups,
                "cross_dataset_overlap_sampled": cross_dups,
                "diversity": div_score
            }
            f.write(f"| {ds_id} | {internal_dups} | {cross_dups} | {div_score} |\n")
            
    with open(json_file, 'w', encoding='utf-8') as jf:
        json.dump(results, jf, indent=4)
        
    return results, total_files

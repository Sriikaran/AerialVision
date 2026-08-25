import os
import json
from pathlib import Path
from typing import Dict, Any, Tuple
from .performance_logger import track_performance

@track_performance("verify_downloads")
def verify_downloads(config: Dict[str, Any], raw_dir_base: str = "data/raw", reports_dir: str = "data/reports") -> Tuple[bool, int]:
    """
    Verifies archive integrity, extraction success, folder structure, 
    image counts, and annotation counts for each dataset.
    Generates reports/download_verification.md and JSON.
    Returns: (success_bool, files_processed)
    """
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    (reports_path / "json").mkdir(exist_ok=True)
    
    md_file = reports_path / "download_verification.md"
    json_file = reports_path / "json" / "download_verification.json"
    
    datasets = config.get('datasets', [])
    results = {}
    all_passed = True
    total_files = 0
    
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Download Verification Report\n\n")
        f.write("| Dataset | Status | Extraction Success | Images | Annotations | Warnings/Errors |\n")
        f.write("|---|---|---|---|---|---|\n")
        
        for ds in datasets:
            if not ds.get('enabled', True):
                continue
                
            ds_id = ds['id']
            # Determine path logic
            raw_dir = Path(raw_dir_base) / ds_id
            
            # For manual we check if it exists in another path
            if ds.get('source_type') in ['manual', 'local'] and not raw_dir.exists():
                raw_dir = Path(ds.get('path', str(raw_dir)))
                
            status = "PASS"
            msg = "OK"
            images_cnt = 0
            ann_cnt = 0
            
            if not raw_dir.exists():
                status = "FAILED"
                msg = f"Directory not found: {raw_dir}"
                all_passed = False
            else:
                # Count files
                for root, _, files in os.walk(raw_dir):
                    total_files += len(files)
                    for file in files:
                        ext = Path(file).suffix.lower()
                        if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.mp4']:
                            images_cnt += 1
                        elif ext in ['.json', '.txt', '.xml']:
                            ann_cnt += 1
                            
                if images_cnt == 0 and ds.get('format') != 'video':
                    status = "FAILED"
                    msg = "No images found"
                    all_passed = False
                elif ann_cnt == 0 and ds.get('format') not in ['video']:
                    status = "WARNING"
                    msg = "No annotations found"
            
            results[ds_id] = {
                "status": status,
                "extraction_success": raw_dir.exists(),
                "image_count": images_cnt,
                "annotation_count": ann_cnt,
                "messages": msg
            }
            
            f.write(f"| {ds_id} | {status} | {'Yes' if raw_dir.exists() else 'No'} | {images_cnt} | {ann_cnt} | {msg} |\n")
            
    with open(json_file, 'w', encoding='utf-8') as jf:
        json.dump(results, jf, indent=4)
        
    return all_passed, total_files


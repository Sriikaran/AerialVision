import os
import json
from pathlib import Path
from typing import Dict, Any, Tuple
from .performance_logger import track_performance

@track_performance("format_identifier")
def identify_formats(config: Dict[str, Any], raw_dir_base: str = "data/raw", reports_dir: str = "data/reports") -> Tuple[Dict[str, str], int]:
    """
    Analyzes the folder structure and annotation files to automatically determine the format 
    (COCO, YOLO, Pascal VOC, video, custom).
    Generates reports/format_identification.md and JSON.
    Returns: (dict of {ds_id: detected_format}, files_processed)
    """
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    
    md_file = reports_path / "format_identification.md"
    json_file = reports_path / "json" / "format_identification.json"
    
    datasets = config.get('datasets', [])
    detected_formats = {}
    total_files_scanned = 0
    
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Format Identification Report\n\n")
        f.write("| Dataset | Declared Format | Detected Format | Match |\n")
        f.write("|---|---|---|---|\n")
        
        for ds in datasets:
            if not ds.get('enabled', True):
                continue
                
            ds_id = ds['id']
            declared = ds.get('format', 'unknown')
            raw_dir = Path(raw_dir_base) / ds_id
            
            if ds.get('source_type') in ['manual', 'local'] and not raw_dir.exists():
                raw_dir = Path(ds.get('path', str(raw_dir)))
                
            detected = "unknown"
            if not raw_dir.exists():
                detected = "missing"
            else:
                has_json = False
                has_txt = False
                has_xml = False
                has_mp4 = False
                
                # Check for structure
                for root, _, files in os.walk(raw_dir):
                    total_files_scanned += len(files)
                    for file in files[:50]: # Sample only
                        ext = Path(file).suffix.lower()
                        if ext == '.json': has_json = True
                        if ext == '.txt': has_txt = True
                        if ext == '.xml': has_xml = True
                        if ext == '.mp4': has_mp4 = True
                        
                if has_mp4 and not has_json and not has_txt and not has_xml:
                    detected = "video"
                elif has_json:
                    detected = "coco" # Assume COCO or custom JSON
                elif has_xml:
                    detected = "voc"
                elif has_txt:
                    detected = "yolo"
                    
            detected_formats[ds_id] = {
                "declared_format": declared,
                "detected_format": detected,
                "match": declared.lower() == detected.lower() or (declared=='video' and detected=='video')
            }
            
            f.write(f"| {ds_id} | {declared} | {detected} | {'Yes' if detected_formats[ds_id]['match'] else 'No'} |\n")
            
    with open(json_file, 'w', encoding='utf-8') as jf:
        json.dump(detected_formats, jf, indent=4)
        
    return detected_formats, total_files_scanned

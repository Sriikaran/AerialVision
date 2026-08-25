import os
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Any, Tuple
from .performance_logger import track_performance

@track_performance("content_analyzer")
def analyze_content(config: Dict[str, Any], raw_dir_base: str = "data/raw", reports_dir: str = "data/reports") -> Tuple[Dict[str, Any], int]:
    """
    Computes dataset statistics including bounding box counts and extracted frame counts directly from raw data.
    Generates reports/source_dataset_statistics.md and JSON.
    Returns: (stats_dict, files_processed)
    """
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    
    md_file = reports_path / "source_dataset_statistics.md"
    json_file = reports_path / "json" / "source_dataset_statistics.json"
    
    datasets = config.get('datasets', [])
    results = {}
    total_files = 0
    
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Source Dataset Statistics\n\n")
        f.write("| Dataset | Format | Images | Bounding Boxes |\n")
        f.write("|---|---|---|---|\n")
        
        for ds in datasets:
            if not ds.get('enabled', True):
                continue
                
            ds_id = ds['id']
            fmt = ds.get('format', 'unknown').lower()
            raw_dir = Path(raw_dir_base) / ds_id
            
            if ds.get('source_type') in ['manual', 'local'] and not raw_dir.exists():
                raw_dir = Path(ds.get('path', str(raw_dir)))
                
            img_count = 0
            bbox_count = 0
            
            if raw_dir.exists():
                print(f"Scanning {ds_id} at {raw_dir}")
                for root, _, files in os.walk(raw_dir):
                    total_files += len(files)
                    for file in files:
                        ext = Path(file).suffix.lower()
                        if ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                            img_count += 1
                        
                        # Heuristic counting
                        if fmt == 'yolo' and ext == '.txt':
                            try:
                                with open(os.path.join(root, file), 'r') as txt_f:
                                    bbox_count += sum(1 for line in txt_f if line.strip())
                            except Exception: pass
                        elif fmt == 'voc' and ext == '.xml':
                            try:
                                tree = ET.parse(os.path.join(root, file))
                                xml_root = tree.getroot()
                                bbox_count += len(xml_root.findall('.//object'))
                            except Exception: pass
                        elif fmt == 'coco' and ext == '.json':
                            try:
                                with open(os.path.join(root, file), 'r') as json_f:
                                    data = json.load(json_f)
                                    if 'annotations' in data:
                                        bbox_count += len(data['annotations'])
                            except Exception: pass

            results[ds_id] = {
                "images": img_count,
                "bboxes": bbox_count
            }
            f.write(f"| {ds_id} | {fmt} | {img_count} | {bbox_count} |\n")
            print(f"Done scanning {ds_id} with {img_count} images and {bbox_count} bboxes")
            
    with open(json_file, 'w', encoding='utf-8') as jf:
        json.dump(results, jf, indent=4)
        
    return results, total_files

import os
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Any, Tuple
from .performance_logger import track_performance

@track_performance("annotation_auditor")
def audit_annotations(config: Dict[str, Any], raw_dir_base: str = "data/raw", reports_dir: str = "data/reports") -> Tuple[Dict[str, Any], int]:
    """
    Checks raw annotations for validity (inside image, positive dims).
    """
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    
    md_file = reports_path / "annotation_validation.md"
    json_file = reports_path / "json" / "annotation_validation.json"
    
    datasets = config.get('datasets', [])
    results = {}
    total_files = 0
    
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Annotation Validation Report\n\n")
        f.write("| Dataset | Invalid Boxes | Negative Dims | Out of Bounds |\n")
        f.write("|---|---|---|---|\n")
        
        for ds in datasets:
            if not ds.get('enabled', True):
                continue
                
            ds_id = ds['id']
            fmt = ds.get('format', 'unknown').lower()
            raw_dir = Path(raw_dir_base) / ds_id
            
            if ds.get('source_type') == 'manual' and not raw_dir.exists():
                raw_dir = Path(ds.get('path', str(raw_dir)))
                
            invalid = 0
            neg_dims = 0
            oob = 0
            
            if raw_dir.exists():
                for root, _, files in os.walk(raw_dir):
                    total_files += len(files)
                    for file in files:
                        ext = Path(file).suffix.lower()
                        
                        if fmt == 'yolo' and ext == '.txt':
                            try:
                                with open(os.path.join(root, file), 'r') as txt_f:
                                    for line in txt_f:
                                        parts = line.strip().split()
                                        if len(parts) >= 5:
                                            _, x, y, w, h = map(float, parts[:5])
                                            if w <= 0 or h <= 0:
                                                neg_dims += 1
                                                invalid += 1
                                            elif x < 0 or y < 0 or x > 1 or y > 1:
                                                oob += 1
                                                invalid += 1
                            except Exception: pass
                            
                        elif fmt == 'voc' and ext == '.xml':
                            try:
                                tree = ET.parse(os.path.join(root, file))
                                xml_root = tree.getroot()
                                for obj in xml_root.findall('.//object'):
                                    bndbox = obj.find('bndbox')
                                    if bndbox is not None:
                                        xmin = float(bndbox.find('xmin').text)
                                        ymin = float(bndbox.find('ymin').text)
                                        xmax = float(bndbox.find('xmax').text)
                                        ymax = float(bndbox.find('ymax').text)
                                        if xmax <= xmin or ymax <= ymin:
                                            neg_dims += 1
                                            invalid += 1
                                        if xmin < 0 or ymin < 0:
                                            oob += 1
                                            invalid += 1
                            except Exception: pass
                            
                        elif fmt == 'coco' and ext == '.json':
                            try:
                                with open(os.path.join(root, file), 'r') as json_f:
                                    data = json.load(json_f)
                                    for ann in data.get('annotations', []):
                                        bbox = ann.get('bbox', [])
                                        if len(bbox) == 4:
                                            x, y, w, h = bbox
                                            if w <= 0 or h <= 0:
                                                neg_dims += 1
                                                invalid += 1
                                            if x < 0 or y < 0:
                                                oob += 1
                                                invalid += 1
                            except Exception: pass

            results[ds_id] = {
                "invalid_boxes": invalid,
                "negative_dimensions": neg_dims,
                "out_of_bounds": oob
            }
            f.write(f"| {ds_id} | {invalid} | {neg_dims} | {oob} |\n")
            
    with open(json_file, 'w', encoding='utf-8') as jf:
        json.dump(results, jf, indent=4)
        
    return results, total_files

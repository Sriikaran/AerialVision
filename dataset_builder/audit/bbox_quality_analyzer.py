import os
import json
import xml.etree.ElementTree as ET
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple
from .performance_logger import track_performance

@track_performance("bbox_quality_analyzer")
def analyze_bbox_quality(config: Dict[str, Any], raw_dir_base: str = "data/raw", reports_dir: str = "data/reports") -> Tuple[Dict[str, Any], int]:
    """
    Calculates box dimensions, extreme boxes, and detects suspicious annotations (duplicate boxes, whole image boxes).
    """
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    
    md_file = reports_path / "bounding_box_quality.md"
    json_file = reports_path / "json" / "bounding_box_quality.json"
    
    datasets = config.get('datasets', [])
    results = {}
    total_files = 0
    
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Bounding Box Quality Report\n\n")
        f.write("| Dataset | Avg W | Avg H | Whole Image Boxes | Thin/Elongated | Duplicates |\n")
        f.write("|---|---|---|---|---|---|\n")
        
        for ds in datasets:
            if not ds.get('enabled', True):
                continue
                
            ds_id = ds['id']
            fmt = ds.get('format', 'unknown').lower()
            raw_dir = Path(raw_dir_base) / ds_id
            
            if ds.get('source_type') == 'manual' and not raw_dir.exists():
                raw_dir = Path(ds.get('path', str(raw_dir)))
                
            ws, hs = [], []
            whole_image = 0
            thin = 0
            duplicates = 0
            
            if raw_dir.exists():
                for root, _, files in os.walk(raw_dir):
                    total_files += len(files)
                    for file in files:
                        ext = Path(file).suffix.lower()
                        file_boxes = []
                        
                        if fmt == 'yolo' and ext == '.txt':
                            try:
                                with open(os.path.join(root, file), 'r') as txt_f:
                                    for line in txt_f:
                                        parts = line.strip().split()
                                        if len(parts) >= 5:
                                            x, y, w, h = map(float, parts[1:5])
                                            # Normalized coords
                                            if w > 0.95 and h > 0.95: whole_image += 1
                                            if w/h > 10 or h/w > 10: thin += 1
                                            file_boxes.append((x, y, w, h))
                                            ws.append(w); hs.append(h)
                            except Exception: pass
                            
                        elif fmt == 'voc' and ext == '.xml':
                            try:
                                tree = ET.parse(os.path.join(root, file))
                                xml_root = tree.getroot()
                                
                                img_w, img_h = 1000, 1000 # default fallback
                                size_node = xml_root.find('size')
                                if size_node is not None:
                                    img_w = float(size_node.find('width').text or 1000)
                                    img_h = float(size_node.find('height').text or 1000)
                                    
                                for obj in xml_root.findall('.//object'):
                                    bndbox = obj.find('bndbox')
                                    if bndbox is not None:
                                        xmin = float(bndbox.find('xmin').text)
                                        ymin = float(bndbox.find('ymin').text)
                                        xmax = float(bndbox.find('xmax').text)
                                        ymax = float(bndbox.find('ymax').text)
                                        w = xmax - xmin
                                        h = ymax - ymin
                                        
                                        if w > img_w * 0.95 and h > img_h * 0.95: whole_image += 1
                                        if h > 0 and w > 0 and (w/h > 10 or h/w > 10): thin += 1
                                        
                                        file_boxes.append((xmin, ymin, w, h))
                                        ws.append(w); hs.append(h)
                            except Exception: pass
                            
                        elif fmt == 'coco' and ext == '.json':
                            try:
                                with open(os.path.join(root, file), 'r') as json_f:
                                    data = json.load(json_f)
                                    # Too slow to match images to annotations precisely in this quick heuristic, 
                                    # just checking raw box coords.
                                    for ann in data.get('annotations', []):
                                        bbox = ann.get('bbox', [])
                                        if len(bbox) == 4:
                                            x, y, w, h = bbox
                                            if h > 0 and w > 0 and (w/h > 10 or h/w > 10): thin += 1
                                            # We don't have img dims here easily without cross ref, so skip whole_image
                                            file_boxes.append((x, y, w, h))
                                            ws.append(w); hs.append(h)
                            except Exception: pass
                            
                        # Duplicate check per image
                        if len(file_boxes) > 1:
                            unique_boxes = set(file_boxes)
                            duplicates += (len(file_boxes) - len(unique_boxes))

            avg_w = np.mean(ws) if ws else 0
            avg_h = np.mean(hs) if hs else 0
            
            results[ds_id] = {
                "avg_width": float(avg_w),
                "avg_height": float(avg_h),
                "whole_image_boxes": int(whole_image),
                "thin_elongated_boxes": int(thin),
                "duplicate_boxes_same_img": int(duplicates)
            }
            f.write(f"| {ds_id} | {avg_w:.2f} | {avg_h:.2f} | {whole_image} | {thin} | {duplicates} |\n")
            
    with open(json_file, 'w', encoding='utf-8') as jf:
        json.dump(results, jf, indent=4)
        
    return results, total_files

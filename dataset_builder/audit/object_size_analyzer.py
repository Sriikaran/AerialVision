import os
import json
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any, Tuple
from .performance_logger import track_performance

@track_performance("object_size_analyzer")
def analyze_object_sizes(config: Dict[str, Any], raw_dir_base: str = "data/raw", reports_dir: str = "data/reports") -> Tuple[Dict[str, Any], int]:
    """
    Analyzes bounding box sizes, calculates percentages below thresholds (16px, 32px, 64px).
    Generates small_object_readiness.md, JSON, and object_size_histogram.png.
    """
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    
    md_file = reports_path / "small_object_readiness.md"
    json_file = reports_path / "json" / "object_size_statistics.json"
    plot_file = reports_path / "dashboard" / "object_size_histogram.png"
    plot_file.parent.mkdir(parents=True, exist_ok=True)
    
    datasets = config.get('datasets', [])
    results = {}
    total_files = 0
    
    # We will assume a default image resolution of 1920x1080 if not provided, 
    # to convert YOLO normalized coords to pixels approximately.
    DEFAULT_W, DEFAULT_H = 1920, 1080
    
    all_areas = []
    
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Small Object Readiness Analysis\n\n")
        f.write("| Dataset | Avg Area (px) | Median Area | <16px | <32px | <64px | Recommendation |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        
        for ds in datasets:
            if not ds.get('enabled', True):
                continue
                
            ds_id = ds['id']
            fmt = ds.get('format', 'unknown').lower()
            raw_dir = Path(raw_dir_base) / ds_id
            
            if ds.get('source_type') == 'manual' and not raw_dir.exists():
                raw_dir = Path(ds.get('path', str(raw_dir)))
                
            areas = []
            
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
                                            w = float(parts[3]) * DEFAULT_W
                                            h = float(parts[4]) * DEFAULT_H
                                            areas.append(w * h)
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
                                        areas.append((xmax - xmin) * (ymax - ymin))
                            except Exception: pass
                            
                        elif fmt == 'coco' and ext == '.json':
                            try:
                                with open(os.path.join(root, file), 'r') as json_f:
                                    data = json.load(json_f)
                                    for ann in data.get('annotations', []):
                                        bbox = ann.get('bbox', [])
                                        if len(bbox) == 4:
                                            areas.append(bbox[2] * bbox[3])
                            except Exception: pass

            all_areas.extend(areas)
            total_objs = len(areas)
            
            if total_objs > 0:
                areas_arr = np.array(areas)
                avg_area = np.mean(areas_arr)
                med_area = np.median(areas_arr)
                
                # Assume sqrt(area) for pixel thresholding
                sqrt_areas = np.sqrt(areas_arr)
                pct_16 = (np.sum(sqrt_areas < 16) / total_objs) * 100
                pct_32 = (np.sum(sqrt_areas < 32) / total_objs) * 100
                pct_64 = (np.sum(sqrt_areas < 64) / total_objs) * 100
                
                rec = "Sufficient coverage"
                if pct_32 > 50:
                    rec = "Recommend SAHI / High small-object density"
                elif pct_32 < 5:
                    rec = "Insufficient small-object coverage"
                    
                results[ds_id] = {
                    "avg_area": float(avg_area),
                    "median_area": float(med_area),
                    "pct_under_16px": float(pct_16),
                    "pct_under_32px": float(pct_32),
                    "pct_under_64px": float(pct_64),
                    "recommendation": rec
                }
                
                f.write(f"| {ds_id} | {avg_area:.1f} | {med_area:.1f} | {pct_16:.1f}% | {pct_32:.1f}% | {pct_64:.1f}% | {rec} |\n")
            else:
                f.write(f"| {ds_id} | N/A | N/A | N/A | N/A | N/A | N/A |\n")

    with open(json_file, 'w', encoding='utf-8') as jf:
        json.dump(results, jf, indent=4)
        
    # Generate histogram
    if all_areas:
        plt.figure(figsize=(10, 6))
        # Use sqrt area for better visualization of linear pixel dimensions
        plt.hist(np.sqrt(np.clip(all_areas, 0, 100000)), bins=50, color='skyblue', edgecolor='black')
        plt.title('Object Size Distribution (sqrt of area)')
        plt.xlabel('Approximate Box Dimension (px)')
        plt.ylabel('Frequency')
        plt.grid(axis='y', alpha=0.75)
        plt.savefig(plot_file)
        plt.close()
        
    return results, total_files

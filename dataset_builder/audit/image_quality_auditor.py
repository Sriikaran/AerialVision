import os
import json
import random
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Dict, Any, Tuple
from .performance_logger import track_performance

@track_performance("image_quality_auditor")
def audit_image_quality(config: Dict[str, Any], raw_dir_base: str = "data/raw", reports_dir: str = "data/reports", sample_limit: int = 1000) -> Tuple[Dict[str, Any], int]:
    """
    Calculates resolution, brightness, contrast, blur score, and aspect ratio.
    Detects corrupt images.
    """
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    
    md_file = reports_path / "image_quality_report.md"
    json_file = reports_path / "json" / "image_quality_report.json"
    
    datasets = config.get('datasets', [])
    results = {}
    total_files_processed = 0
    
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Image Quality Report\n\n")
        f.write("| Dataset | Corrupt Files | Avg Resolution | Avg Blur Score | Avg Brightness | Aspect Ratios |\n")
        f.write("|---|---|---|---|---|---|\n")
        
        for ds in datasets:
            if not ds.get('enabled', True) or ds.get('format') == 'video':
                continue
                
            ds_id = ds['id']
            raw_dir = Path(raw_dir_base) / ds_id
            if ds.get('source_type') == 'manual' and not raw_dir.exists():
                raw_dir = Path(ds.get('path', str(raw_dir)))
                
            corrupt = 0
            image_paths = []
            
            if raw_dir.exists():
                for root, _, files in os.walk(raw_dir):
                    for file in files:
                        ext = Path(file).suffix.lower()
                        if ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                            path = os.path.join(root, file)
                            image_paths.append(path)
                            # Quick corrupt check via file size
                            try:
                                if os.path.getsize(path) == 0:
                                    corrupt += 1
                                    continue
                            except OSError:
                                corrupt += 1
            
            total_files_processed += len(image_paths)
            
            # Sample for deep analysis
            sample_paths = random.sample(image_paths, min(len(image_paths), sample_limit))
            
            widths, heights = [], []
            blurs = []
            brightnesses = []
            aspect_ratios = []
            
            for path in sample_paths:
                try:
                    img = cv2.imread(path)
                    if img is None:
                        corrupt += 1
                        continue
                    
                    h, w = img.shape[:2]
                    widths.append(w)
                    heights.append(h)
                    aspect_ratios.append(round(w / h, 2) if h > 0 else 0)
                    
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    blurs.append(cv2.Laplacian(gray, cv2.CV_64F).var())
                    brightnesses.append(np.mean(gray))
                    
                except Exception:
                    corrupt += 1
                    
            avg_w = int(np.mean(widths)) if widths else 0
            avg_h = int(np.mean(heights)) if heights else 0
            avg_blur = round(np.mean(blurs), 2) if blurs else 0
            avg_bright = round(np.mean(brightnesses), 2) if brightnesses else 0
            
            unique_ratios = list(set(aspect_ratios))
            top_ratios = unique_ratios[:3]
            
            results[ds_id] = {
                "corrupt_images": corrupt,
                "avg_resolution": [avg_w, avg_h],
                "avg_blur": avg_blur,
                "avg_brightness": avg_bright,
                "sample_size": len(sample_paths)
            }
            
            f.write(f"| {ds_id} | {corrupt} | {avg_w}x{avg_h} | {avg_blur} | {avg_bright} | {top_ratios} |\n")
            
    with open(json_file, 'w', encoding='utf-8') as jf:
        json.dump(results, jf, indent=4)
        
    return results, total_files_processed

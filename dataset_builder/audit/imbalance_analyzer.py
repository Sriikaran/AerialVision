import os
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Any, Tuple
from collections import Counter
from .performance_logger import track_performance

@track_performance("imbalance_analyzer")
def analyze_imbalance(config: Dict[str, Any], raw_dir_base: str = "data/raw", reports_dir: str = "data/reports") -> Tuple[Dict[str, Any], int]:
    """
    Calculates class instances, percentages, and minority/majority ratios.
    Generates reports/class_distribution.md and JSON.
    """
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    
    md_file = reports_path / "class_distribution.md"
    json_file = reports_path / "json" / "class_distribution.json"
    
    datasets = config.get('datasets', [])
    results = {}
    total_files = 0
    
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Class Imbalance Report\n\n")
        f.write("| Dataset | Class | Count | Percentage | Status |\n")
        f.write("|---|---|---|---|---|\n")
        
        for ds in datasets:
            if not ds.get('enabled', True):
                continue
                
            ds_id = ds['id']
            fmt = ds.get('format', 'unknown').lower()
            raw_dir = Path(raw_dir_base) / ds_id
            
            if ds.get('source_type') == 'manual' and not raw_dir.exists():
                raw_dir = Path(ds.get('path', str(raw_dir)))
                
            class_counts = Counter()
            
            if raw_dir.exists():
                for root, _, files in os.walk(raw_dir):
                    total_files += len(files)
                    for file in files:
                        ext = Path(file).suffix.lower()
                        
                        if fmt == 'yolo' and ext == '.txt' and file not in ['classes.txt', 'obj.names']:
                            try:
                                with open(os.path.join(root, file), 'r') as txt_f:
                                    for line in txt_f:
                                        parts = line.strip().split()
                                        if len(parts) >= 5:
                                            class_counts[parts[0]] += 1
                            except Exception: pass
                            
                        elif fmt == 'voc' and ext == '.xml':
                            try:
                                tree = ET.parse(os.path.join(root, file))
                                xml_root = tree.getroot()
                                for obj in xml_root.findall('.//object'):
                                    name = obj.find('name')
                                    if name is not None and name.text:
                                        class_counts[name.text] += 1
                            except Exception: pass
                            
                        elif fmt == 'coco' and ext == '.json':
                            try:
                                with open(os.path.join(root, file), 'r') as json_f:
                                    data = json.load(json_f)
                                    for ann in data.get('annotations', []):
                                        cat_id = ann.get('category_id')
                                        if cat_id is not None:
                                            class_counts[str(cat_id)] += 1
                            except Exception: pass

            total_instances = sum(class_counts.values())
            
            ds_results = {}
            if total_instances > 0:
                max_count = max(class_counts.values())
                min_count = min(class_counts.values())
                
                for cls, count in class_counts.items():
                    pct = (count / total_instances) * 100
                    ratio = max_count / count if count > 0 else 0
                    
                    status = "Balanced"
                    if ratio > 10:
                        status = "Severe imbalance"
                    elif ratio > 3:
                        status = "Mild imbalance"
                        
                    ds_results[cls] = {
                        "count": count,
                        "percentage": round(pct, 2),
                        "status": status
                    }
                    f.write(f"| {ds_id} | {cls} | {count} | {pct:.1f}% | {status} |\n")
            else:
                f.write(f"| {ds_id} | None | 0 | 0.0% | N/A |\n")
                
            results[ds_id] = ds_results
            
    with open(json_file, 'w', encoding='utf-8') as jf:
        json.dump(results, jf, indent=4)
        
    return results, total_files

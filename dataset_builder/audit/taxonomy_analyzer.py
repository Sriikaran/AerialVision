import os
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Any, Tuple
from .performance_logger import track_performance

@track_performance("taxonomy_analyzer")
def analyze_taxonomy(config: Dict[str, Any], raw_dir_base: str = "data/raw", reports_dir: str = "data/reports") -> Tuple[Dict[str, Any], int]:
    """
    Extracts native class names directly from the raw dataset annotations.
    """
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    
    md_file = reports_path / "class_taxonomy.md"
    json_file = reports_path / "json" / "class_taxonomy.json"
    
    datasets = config.get('datasets', [])
    results = {}
    total_files = 0
    
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Class Taxonomy Report\n\n")
        f.write("| Dataset | Native Classes |\n")
        f.write("|---|---|\n")
        
        for ds in datasets:
            if not ds.get('enabled', True):
                continue
                
            ds_id = ds['id']
            fmt = ds.get('format', 'unknown').lower()
            raw_dir = Path(raw_dir_base) / ds_id
            
            if ds.get('source_type') == 'manual' and not raw_dir.exists():
                raw_dir = Path(ds.get('path', str(raw_dir)))
                
            native_classes = set()
            
            if raw_dir.exists():
                for root, _, files in os.walk(raw_dir):
                    total_files += len(files)
                    for file in files:
                        ext = Path(file).suffix.lower()
                        
                        if fmt == 'yolo' and file in ['classes.txt', 'obj.names']:
                            try:
                                with open(os.path.join(root, file), 'r') as txt_f:
                                    for line in txt_f:
                                        if line.strip():
                                            native_classes.add(line.strip())
                            except Exception: pass
                            
                        elif fmt == 'voc' and ext == '.xml':
                            try:
                                tree = ET.parse(os.path.join(root, file))
                                xml_root = tree.getroot()
                                for obj in xml_root.findall('.//object'):
                                    name = obj.find('name')
                                    if name is not None and name.text:
                                        native_classes.add(name.text)
                            except Exception: pass
                            
                        elif fmt == 'coco' and ext == '.json':
                            try:
                                with open(os.path.join(root, file), 'r') as json_f:
                                    data = json.load(json_f)
                                    for cat in data.get('categories', []):
                                        if 'name' in cat:
                                            native_classes.add(cat['name'])
                            except Exception: pass

            classes_list = sorted(list(native_classes))
            results[ds_id] = classes_list
            f.write(f"| {ds_id} | {', '.join(classes_list) if classes_list else 'Unknown/None'} |\n")
            
    with open(json_file, 'w', encoding='utf-8') as jf:
        json.dump(results, jf, indent=4)
        
    return results, total_files

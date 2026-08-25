import os
import cv2
import json
from pathlib import Path
from datetime import datetime
from dataset_builder.converters.base import BaseConverter

class YoloToCocoConverter(BaseConverter):
    def convert(self):
        output_json = self.output_dir / "annotations.json"
        coco = self._create_base_coco()
        
        # 1. Resolve classes
        classes = []
        classes_file = None
        data_yaml = None
        for root, _, files in os.walk(self.input_dir):
            if "classes.txt" in files:
                classes_file = Path(root) / "classes.txt"
            if "obj.names" in files:
                classes_file = Path(root) / "obj.names"
            if "data.yaml" in files:
                data_yaml = Path(root) / "data.yaml"
                
        if classes_file:
            with open(classes_file, 'r') as f:
                classes = [line.strip() for line in f if line.strip()]
        elif data_yaml:
            import yaml
            with open(data_yaml, 'r') as f:
                d = yaml.safe_load(f)
                if 'names' in d:
                    if isinstance(d['names'], list):
                        classes = d['names']
                    elif isinstance(d['names'], dict):
                        classes = [d['names'][k] for k in sorted(d['names'].keys())]
        elif self.config.get('categories'):
            classes = self.config['categories']
            
        for i, c in enumerate(classes):
            coco['categories'].append({"id": i, "name": c, "supercategory": "none"})
            
        # 2. Find images and labels
        img_extensions = ['.jpg', '.jpeg', '.png', '.webp']
        images = []
        for root, _, files in os.walk(self.input_dir):
            for file in files:
                if Path(file).suffix.lower() in img_extensions:
                    images.append(Path(root) / file)
                    
        img_id_counter = 1
        ann_id_counter = 1
        
        # Build global label catalog to handle arbitrary folder structures
        label_catalog = {}
        for root, _, files in os.walk(self.input_dir):
            for file in files:
                if file.endswith('.txt') and file != 'classes.txt':
                    stem = Path(file).stem
                    if stem not in label_catalog:
                        label_catalog[stem] = set()
                    label_catalog[stem].add(Path(root) / file)
        
        for img_path in images:
            stem = img_path.stem
            label_path = None
            
            candidates = label_catalog.get(stem, set())
            if not candidates:
                stem_replaced = stem.replace("image", "label")
                candidates = label_catalog.get(stem_replaced, set())
                
            if len(candidates) == 1:
                label_path = list(candidates)[0]
            elif len(candidates) > 1:
                # Fast path for standard YOLO hierarchy: .../images/1.jpg -> .../labels/1.txt
                fast_cand = img_path.parent.parent / "labels" / (stem + ".txt")
                fast_cand_2 = img_path.parent.parent / "labels" / img_path.parent.name / (stem + ".txt")
                if fast_cand in candidates:
                    label_path = fast_cand
                elif fast_cand_2 in candidates:
                    label_path = fast_cand_2
                else:
                    # Fallback disambiguation
                    img_parts = set(img_path.parts)
                    best_match = None
                    max_overlap = -1
                    for cand in candidates:
                        overlap = len(img_parts.intersection(cand.parts))
                        if overlap > max_overlap:
                            max_overlap = overlap
                            best_match = cand
                    label_path = best_match
                    
            if not label_path:
                self.log["orphan_images"].append(str(img_path.name))
                continue
                
            from PIL import Image
            try:
                with Image.open(str(img_path)) as img_obj:
                    w_img, h_img = img_obj.size
            except Exception as e:
                self.log_warning(f"Failed to read image {img_path}: {e}")
                continue
            
            img_info = {
                "id": img_id_counter,
                "file_name": img_path.name,
                "width": w_img,
                "height": h_img,
                "original_image_name": str(img_path.relative_to(self.input_dir)),
                "source_dataset": self.dataset_id
            }
            coco['images'].append(img_info)
            
            # Parse label
            with open(label_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line: continue
                    
                    # Dialect detection: comma vs space
                    if ',' in line:
                        parts = line.split(',')
                    else:
                        parts = line.split()
                        
                    if len(parts) < 5: continue
                    
                    try:
                        # Dialect: VisDrone (x, y, w, h, score, class, trunc, occ)
                        if len(parts) >= 6 and ',' in line:
                            x_min = float(parts[0])
                            y_min = float(parts[1])
                            w = float(parts[2])
                            h = float(parts[3])
                            class_id = int(parts[5])
                        elif len(parts) == 5:
                            # Standard YOLO Detection (class_id, cx, cy, w, h)
                            class_id = int(parts[0])
                            cx, cy, w, h = map(float, parts[1:5])
                            
                            if w <= 1.0 and h <= 1.0:
                                cx *= w_img
                                w *= w_img
                                cy *= h_img
                                h *= h_img
                            else:
                                self.log_correction(f"Unnormalized coords detected in {label_path.name}")
                                
                            x_min = cx - (w / 2)
                            y_min = cy - (h / 2)
                        else:
                            # Polygon segmentation
                            class_id = int(parts[0])
                            coords = list(map(float, parts[1:]))
                            xs = coords[0::2]
                            ys = coords[1::2]
                            
                            if max(xs) <= 1.0 and max(ys) <= 1.0:
                                xs = [x * w_img for x in xs]
                                ys = [y * h_img for y in ys]
                                
                            x_min = min(xs)
                            y_min = min(ys)
                            w = max(xs) - x_min
                            h = max(ys) - y_min
                    except Exception as e:
                        self.log_warning(f"Failed to parse line in {label_path.name}: {e}")
                        continue
                        
                    # Bound checking
                    x_min = max(0, min(x_min, w_img - 1))
                    y_min = max(0, min(y_min, h_img - 1))
                    w = max(1, min(w, w_img - x_min))
                    h = max(1, min(h, h_img - y_min))
                    
                    # Register class dynamically if unknown
                    if class_id >= len(coco['categories']):
                        while len(coco['categories']) <= class_id:
                            cid = len(coco['categories'])
                            coco['categories'].append({"id": cid, "name": f"class_{cid}", "supercategory": "none"})
                            
                    ann_info = {
                        "id": ann_id_counter,
                        "image_id": img_id_counter,
                        "category_id": class_id,
                        "bbox": [x_min, y_min, w, h],
                        "area": w * h,
                        "iscrowd": 0,
                        "original_annotation_id": f"{label_path.name}_{ann_id_counter}",
                        "original_category": str(class_id),
                        "conversion_timestamp": datetime.now().isoformat()
                    }
                    coco['annotations'].append(ann_info)
                    ann_id_counter += 1
                    
            img_id_counter += 1
            
        with open(output_json, 'w') as f:
            json.dump(coco, f)
            
        return output_json

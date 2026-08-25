import os
import json
import random
import cv2
from pathlib import Path

class VisualQA:
    def __init__(self, coco_path, raw_input_dir, qa_output_dir):
        self.coco_path = Path(coco_path)
        self.raw_input_dir = Path(raw_input_dir)
        self.qa_output_dir = Path(qa_output_dir)
        self.coco = None

    def generate(self):
        with open(self.coco_path, 'r', encoding='utf-8') as f:
            self.coco = json.load(f)
            
        if not self.coco.get('images'):
            print("VisualQA: No images found, skipping.")
            return

        self.qa_output_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. 10 random
        # 2. 5 smallest objects
        # 3. 5 largest objects
        # 4. 5 densest objects
        
        img_to_anns = {img['id']: [] for img in self.coco['images']}
        for ann in self.coco.get('annotations', []):
            img_to_anns[ann['image_id']].append(ann)
            
        images = self.coco['images']
        
        # Random
        random_imgs = random.sample(images, min(10, len(images)))
        
        # Size (if there are annotations)
        valid_anns = [a for a in self.coco.get('annotations', []) if 'bbox' in a]
        small_imgs = []
        large_imgs = []
        
        if valid_anns:
            valid_anns.sort(key=lambda a: a['bbox'][2] * a['bbox'][3])
            small_ann_img_ids = []
            for a in valid_anns:
                if a['image_id'] not in small_ann_img_ids:
                    small_ann_img_ids.append(a['image_id'])
                if len(small_ann_img_ids) >= 5: break
                
            large_ann_img_ids = []
            for a in reversed(valid_anns):
                if a['image_id'] not in large_ann_img_ids:
                    large_ann_img_ids.append(a['image_id'])
                if len(large_ann_img_ids) >= 5: break
                
            small_imgs = [img for img in images if img['id'] in small_ann_img_ids]
            large_imgs = [img for img in images if img['id'] in large_ann_img_ids]
            
        # Dense
        img_densities = [(img['id'], len(img_to_anns[img['id']])) for img in images]
        img_densities.sort(key=lambda x: x[1], reverse=True)
        dense_imgs = [img for img in images if img['id'] in [x[0] for x in img_densities[:5]]]
        
        # Render
        rendered_ids = set()
        
        def render_set(img_list, prefix):
            for i, img in enumerate(img_list):
                if img['id'] in rendered_ids: continue
                rendered_ids.add(img['id'])
                
                # Check for file
                path = self.raw_input_dir / img.get('original_image_name', img['file_name'])
                if not path.exists():
                    path = self.raw_input_dir / img['file_name']
                    
                if not path.exists():
                    # Try recursive search if flat path fails (common in VisDrone)
                    for root, _, files in os.walk(self.raw_input_dir):
                        if img['file_name'] in files:
                            path = Path(root) / img['file_name']
                            break
                            
                if path.exists():
                    cv_img = cv2.imread(str(path))
                    if cv_img is None: continue
                    
                    for ann in img_to_anns[img['id']]:
                        if 'bbox' in ann:
                            x, y, w, h = [int(v) for v in ann['bbox']]
                            cv2.rectangle(cv_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                            
                    out_path = self.qa_output_dir / f"{prefix}_{i}_{img['file_name']}"
                    cv2.imwrite(str(out_path), cv_img)

        render_set(random_imgs, "random")
        render_set(small_imgs, "small")
        render_set(large_imgs, "large")
        render_set(dense_imgs, "dense")

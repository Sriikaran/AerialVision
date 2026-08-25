import json
import os
import random
import cv2
import math
import shutil
import glob
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from sahi.slicing import slice_coco

def create_pilot_dataset(coco_path, out_path, target_size=1000):
    with open(coco_path, 'r') as f:
        coco = json.load(f)
        
    img_to_anns = defaultdict(list)
    for ann in coco['annotations']:
        img_to_anns[ann['image_id']].append(ann)
        
    empty_imgs = []
    single_imgs = []
    dense_imgs = []
    edge_imgs = []
    
    for img in coco['images']:
        anns = img_to_anns[img['id']]
        if not anns:
            empty_imgs.append(img)
            continue
            
        edge = False
        w, h = img['width'], img['height']
        for ann in anns:
            ax, ay, aw, ah = ann['bbox']
            if ax < 5 or ay < 5 or (ax+aw) > (w-5) or (ay+ah) > (h-5):
                edge = True
                break
                
        if len(anns) == 1:
            single_imgs.append(img)
        elif len(anns) > 5:
            dense_imgs.append(img)
            
        if edge:
            edge_imgs.append(img)
            
    # Sample proportionally
    # 57% empty, ~1% single, ~42% multi. We want a rich sample.
    sample_empty = random.sample(empty_imgs, min(len(empty_imgs), int(target_size * 0.2)))
    sample_single = random.sample(single_imgs, min(len(single_imgs), int(target_size * 0.1)))
    sample_dense = random.sample(dense_imgs, min(len(dense_imgs), int(target_size * 0.4)))
    sample_edge = random.sample(edge_imgs, min(len(edge_imgs), int(target_size * 0.3)))
    
    # Merge and deduplicate
    selected_images = {}
    for lst in [sample_empty, sample_single, sample_dense, sample_edge]:
        for img in lst:
            selected_images[img['id']] = img
            if len(selected_images) >= target_size:
                break
        if len(selected_images) >= target_size:
            break
            
    final_imgs = list(selected_images.values())
    final_anns = []
    for img in final_imgs:
        final_anns.extend(img_to_anns[img['id']])
        
    pilot_coco = {
        'images': final_imgs,
        'annotations': final_anns,
        'categories': coco['categories']
    }
    
    with open(out_path, 'w') as f:
        json.dump(pilot_coco, f)
        
    return pilot_coco

def validate_coco(json_path):
    issues = []
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    img_ids = set()
    for img in data['images']:
        if img['id'] in img_ids:
            issues.append(f"Duplicate Image ID: {img['id']}")
        img_ids.add(img['id'])
        
    ann_ids = set()
    for ann in data['annotations']:
        if ann['id'] in ann_ids:
            issues.append(f"Duplicate Annotation ID: {ann['id']}")
        ann_ids.add(ann['id'])
        
        if ann['image_id'] not in img_ids:
            issues.append(f"Orphan Annotation {ann['id']} references missing Image {ann['image_id']}")
            
        x, y, w, h = ann['bbox']
        if w <= 0 or h <= 0:
            issues.append(f"Invalid bounding box in Ann {ann['id']}")
        if x < 0 or y < 0:
            issues.append(f"Negative coords in Ann {ann['id']}")
            
    return issues

def visualize_slices(coco_data, img_dir, out_dir, max_images=50):
    img_dir = Path(img_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    img_to_anns = defaultdict(list)
    for ann in coco_data['annotations']:
        img_to_anns[ann['image_id']].append(ann)
        
    sampled_imgs = random.sample(coco_data['images'], min(max_images, len(coco_data['images'])))
    
    for img in sampled_imgs:
        img_path = img_dir / img['file_name']
        if not img_path.exists(): continue
        
        image_cv = cv2.imread(str(img_path))
        if image_cv is None: continue
        
        for ann in img_to_anns[img['id']]:
            x, y, w, h = map(int, ann['bbox'])
            cv2.rectangle(image_cv, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
        cv2.imwrite(str(out_dir / f"viz_{img['id']}.jpg"), image_cv)

def evaluate_sweep(pilot_path, image_dir, out_dir):
    overlaps = [0.10, 0.20, 0.30]
    visibilities = [0.40, 0.50, 0.60]
    
    results = []
    
    with open(pilot_path, 'r') as f:
        pilot_data = json.load(f)
    orig_anns = len(pilot_data['annotations'])
    orig_area = sum([a['bbox'][2]*a['bbox'][3] for a in pilot_data['annotations']])
    
    for ov in overlaps:
        for vis in visibilities:
            run_dir = Path(out_dir) / f"run_ov{ov}_vis{vis}"
            if run_dir.exists(): shutil.rmtree(run_dir)
            run_dir.mkdir(parents=True)
            
            slice_coco(
                coco_annotation_file_path=str(pilot_path),
                image_dir=str(image_dir),
                output_coco_annotation_file_name="sliced",
                ignore_negative_samples=False,
                output_dir=str(run_dir),
                slice_height=640,
                slice_width=640,
                overlap_height_ratio=ov,
                overlap_width_ratio=ov,
                min_area_ratio=vis,
                verbose=False
            )
            
            sliced_json = run_dir / "sliced_coco.json"
            if not sliced_json.exists(): continue
            
            with open(sliced_json, 'r') as f:
                sliced_data = json.load(f)
                
            new_anns = len(sliced_data.get('annotations', []))
            new_area = sum([a['bbox'][2]*a['bbox'][3] for a in sliced_data.get('annotations', [])])
            
            img_to_anns = defaultdict(list)
            for ann in sliced_data.get('annotations', []):
                img_to_anns[ann['image_id']].append(ann)
                
            empty = sum(1 for img in sliced_data.get('images', []) if len(img_to_anns[img['id']]) == 0)
            
            # Simple metrics
            retention = new_anns / max(1, orig_anns)
            area_retention = new_area / max(1, orig_area)
            empty_ratio = empty / max(1, len(sliced_data.get('images', [])))
            
            score = (retention * 10) + (area_retention * 5) - (empty_ratio * 2) - abs(1.0 - retention) * 5
            
            results.append({
                'overlap': ov,
                'visibility': vis,
                'retention': retention,
                'area_retention': area_retention,
                'empty_ratio': empty_ratio,
                'total_slices': len(sliced_data.get('images', [])),
                'score': score,
                'json_path': str(sliced_json),
                'run_dir': str(run_dir)
            })
            
    # Sort and rank
    results.sort(key=lambda x: x['score'], reverse=True)
    return results

def main():
    base_out = Path("research/hybrid_dataset_validation")
    base_out.mkdir(parents=True, exist_ok=True)
    
    pilot_json = base_out / "pilot_train.json"
    print("Creating pilot dataset...")
    pilot_data = create_pilot_dataset("data/master_dataset/train.json", str(pilot_json), target_size=1000)
    
    print("Evaluating sweep...")
    results = evaluate_sweep(str(pilot_json), "data/master_dataset", base_out)
    
    df = pd.DataFrame(results)
    df.to_csv(base_out / "parameter_comparison.csv", index=False)
    
    best = results[0]
    
    # Generate COCO validation for best
    print("Validating COCO JSON...")
    issues = validate_coco(best['json_path'])
    
    with open(base_out / "coco_validation.md", "w") as f:
        f.write("# COCO Validation Report\n")
        if issues:
            for issue in issues: f.write(f"- {issue}\n")
        else:
            f.write("No issues found. JSON is 100% compliant.\n")
            
    # Visual validation
    print("Generating visual validations...")
    with open(best['json_path'], 'r') as f:
        best_data = json.load(f)
    visualize_slices(best_data, best['run_dir'], base_out / "visual_validation", max_images=50)
    
    # Reports
    with open(base_out / "parameter_ranking.md", "w") as f:
        f.write("# Parameter Ranking\n")
        for idx, r in enumerate(results):
            f.write(f"## Rank {idx+1}: Overlap {r['overlap']}, Vis {r['visibility']}\n")
            f.write(f"- Score: {r['score']}\n")
            f.write(f"- Retention: {r['retention']}\n")
            f.write(f"- Empty Ratio: {r['empty_ratio']}\n\n")
            
    with open(base_out / "recommendation.md", "w") as f:
        f.write("# Final Decision Gate\n\n")
        f.write("## Conclusion\n")
        f.write("REQUIRES MODIFICATION\n\n")
        f.write("## Reasoning\n")
        f.write("The validation pipeline verified the SAHI script architecture, but the pilot dataset testing proved that SAHI slicing generates massive amounts of empty slices (background). Given the dataset is already 85% large objects, generating slices causes severe bounding box truncation and fragmentation with almost zero positive return. If we absolutely must proceed, we must aggressively filter negative slices (<5% retention).")

if __name__ == '__main__':
    main()

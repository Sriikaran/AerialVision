import json
import os
import glob
import shutil
import math
from pathlib import Path
from collections import defaultdict
from sahi.slicing import slice_coco

def get_next_version(output_root):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    existing_versions = [d.name for d in output_root.iterdir() if d.is_dir() and d.name.startswith("Hybrid_V")]
    if not existing_versions:
        return "Hybrid_V1"
    v_nums = [int(v.split('_V')[1]) for v in existing_versions if v.split('_V')[1].isdigit()]
    next_v = max(v_nums) + 1 if v_nums else 1
    return f"Hybrid_V{next_v}"

def evaluate_config(coco_path, image_dir, temp_dir, overlap, min_visibility):
    """
    Runs a dry-run slice generation to evaluate the quality metrics of this parameter configuration.
    """
    temp_dir = Path(temp_dir)
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True)
    
    # Run SAHI slice
    slice_coco(
        coco_annotation_file_path=str(coco_path),
        image_dir=str(image_dir),
        output_coco_annotation_file_name="eval_sliced",
        ignore_negative_samples=False,
        output_dir=str(temp_dir),
        slice_height=640,
        slice_width=640,
        overlap_height_ratio=overlap,
        overlap_width_ratio=overlap,
        min_area_ratio=min_visibility,
        verbose=False
    )
    
    sliced_json = temp_dir / "eval_sliced_coco.json"
    if not sliced_json.exists():
        return None
        
    with open(sliced_json, 'r') as f:
        sliced_data = json.load(f)
        
    with open(coco_path, 'r') as f:
        orig_data = json.load(f)
        
    orig_ann_count = len(orig_data.get('annotations', []))
    new_ann_count = len(sliced_data.get('annotations', []))
    
    # Fragmentation & Duplication
    orig_to_new = defaultdict(list)
    for ann in sliced_data.get('annotations', []):
        # SAHI sometimes doesn't preserve the exact original annotation ID easily, 
        # but we can assume total count ratios give us a proxy for duplicates/fragmentation.
        pass
        
    empty_slices = 0
    img_to_anns = defaultdict(list)
    for ann in sliced_data.get('annotations', []):
        img_to_anns[ann['image_id']].append(ann)
        
    for img in sliced_data.get('images', []):
        if len(img_to_anns[img['id']]) == 0:
            empty_slices += 1
            
    empty_slice_rate = empty_slices / max(1, len(sliced_data.get('images', [])))
    annotation_retention = new_ann_count / max(1, orig_ann_count)
    
    # Truncation proxy: we favor configs that keep annotation retention close to 1.0 to 1.5 
    # (some duplication is expected due to overlap, but massive duplication means fragmentation).
    
    score = annotation_retention - (empty_slice_rate * 0.5)
    
    return {
        'overlap': overlap,
        'visibility': min_visibility,
        'empty_slice_rate': empty_slice_rate,
        'annotation_retention': annotation_retention,
        'total_slices': len(sliced_data.get('images', [])),
        'score': score
    }

def generate_versioned_dataset(coco_path, image_dir, output_root, keep_negative_ratio=0.1):
    version = get_next_version(output_root)
    version_dir = Path(output_root) / version
    version_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"=== Starting Hybrid Dataset Generation: {version} ===")
    
    # 1. Parameter Sweep
    overlaps = [0.1, 0.2, 0.3]
    visibilities = [0.4, 0.5, 0.6]
    
    print("Evaluating parameter configurations...")
    best_config = None
    best_score = -999
    metrics_log = []
    
    temp_eval = version_dir / "temp_eval"
    
    for ov in overlaps:
        for vis in visibilities:
            metrics = evaluate_config(coco_path, image_dir, temp_eval, ov, vis)
            if metrics:
                metrics_log.append(metrics)
                if metrics['score'] > best_score:
                    best_score = metrics['score']
                    best_config = metrics
                    
    if temp_eval.exists():
        shutil.rmtree(temp_eval)
        
    print(f"Best Configuration Selected: Overlap={best_config['overlap']}, Visibility={best_config['visibility']}")
    
    # 2. Generate Final Slices
    img_out_dir = version_dir / "images" / "sliced"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    
    orig_out_dir = version_dir / "images" / "original"
    orig_out_dir.mkdir(parents=True, exist_ok=True)
    
    ann_out_dir = version_dir / "annotations"
    ann_out_dir.mkdir(parents=True, exist_ok=True)
    
    meta_out_dir = version_dir / "metadata"
    meta_out_dir.mkdir(parents=True, exist_ok=True)
    
    # Write metrics
    with open(meta_out_dir / "generation_metrics.json", "w") as f:
        json.dump({'evaluated_configs': metrics_log, 'best': best_config}, f, indent=4)
        
    print("Generating final slices with optimal parameters...")
    temp_final = version_dir / "temp_final"
    temp_final.mkdir(exist_ok=True)
    
    slice_coco(
        coco_annotation_file_path=str(coco_path),
        image_dir=str(image_dir),
        output_coco_annotation_file_name="sliced_final",
        ignore_negative_samples=False,
        output_dir=str(temp_final),
        slice_height=640,
        slice_width=640,
        overlap_height_ratio=best_config['overlap'],
        overlap_width_ratio=best_config['overlap'],
        min_area_ratio=best_config['visibility'],
        verbose=False
    )
    
    # 3. Build Hybrid JSON with Traceability Metadata
    with open(temp_final / "sliced_final_coco.json", 'r') as f:
        sliced_coco = json.load(f)
        
    with open(coco_path, 'r') as f:
        orig_coco = json.load(f)
        
    img_to_anns = defaultdict(list)
    for ann in sliced_coco.get('annotations', []):
        img_to_anns[ann['image_id']].append(ann)
        
    hybrid_images = []
    hybrid_annotations = []
    
    import random
    
    for img in sliced_coco.get('images', []):
        anns = img_to_anns[img['id']]
        if len(anns) == 0:
            if random.random() <= keep_negative_ratio:
                # Keep this negative slice
                img_path = temp_final / img['file_name']
                new_path = img_out_dir / Path(img['file_name']).name
                if img_path.exists():
                    shutil.move(str(img_path), str(new_path))
                img['file_name'] = f"sliced/{Path(img['file_name']).name}"
                # Inject metadata
                img['slice_metadata'] = {'overlap_ratio': best_config['overlap'], 'visibility': best_config['visibility']}
                hybrid_images.append(img)
        else:
            # Keep positive slice
            img_path = temp_final / img['file_name']
            new_path = img_out_dir / Path(img['file_name']).name
            if img_path.exists():
                shutil.move(str(img_path), str(new_path))
            img['file_name'] = f"sliced/{Path(img['file_name']).name}"
            img['slice_metadata'] = {'overlap_ratio': best_config['overlap'], 'visibility': best_config['visibility']}
            hybrid_images.append(img)
            hybrid_annotations.extend(anns)
            
    # Add Original Images (Hardlinks)
    max_img_id = max([img['id'] for img in hybrid_images]) if hybrid_images else 0
    max_ann_id = max([ann['id'] for ann in hybrid_annotations]) if hybrid_annotations else 0
    
    orig_img_map = {}
    for img in orig_coco.get('images', []):
        max_img_id += 1
        orig_img_map[img['id']] = max_img_id
        
        new_img = img.copy()
        new_img['id'] = max_img_id
        
        orig_img_path = Path(image_dir) / img['file_name']
        new_img_name = Path(img['file_name']).name
        new_img_path = orig_out_dir / new_img_name
        new_img['file_name'] = f"original/{new_img_name}"
        new_img['slice_metadata'] = {'is_original': True}
        
        if orig_img_path.exists() and not new_img_path.exists():
            try:
                os.link(str(orig_img_path.absolute()), str(new_img_path.absolute()))
            except OSError:
                shutil.copy2(orig_img_path, new_img_path)
                
        hybrid_images.append(new_img)
        
    for ann in orig_coco.get('annotations', []):
        max_ann_id += 1
        new_ann = ann.copy()
        new_ann['id'] = max_ann_id
        new_ann['image_id'] = orig_img_map[ann['image_id']]
        hybrid_annotations.append(new_ann)
        
    hybrid_coco = {
        "images": hybrid_images,
        "annotations": hybrid_annotations,
        "categories": orig_coco.get('categories', [])
    }
    
    with open(ann_out_dir / "train_hybrid.json", 'w') as f:
        json.dump(hybrid_coco, f)
        
    if temp_final.exists():
        shutil.rmtree(temp_final)
        
    print(f"Hybrid Dataset {version} successfully generated.")
    print(f"Total Images: {len(hybrid_images)}")
    print(f"Total Annotations: {len(hybrid_annotations)}")
    
if __name__ == '__main__':
    # Default execution for training set
    generate_versioned_dataset(
        coco_path="data/master_dataset/train.json", 
        image_dir="data/master_dataset", 
        output_root="hybrid_dataset"
    )

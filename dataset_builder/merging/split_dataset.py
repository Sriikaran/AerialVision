import json
import random
from collections import defaultdict
import shutil
from pathlib import Path

def split_dataset(merged_coco_path, output_dir, split_ratios=(0.8, 0.1, 0.1), seed=42):
    """
    Partitions the dataset into train/val/test splits.
    Uses Scene-aware / Video-aware partition logic:
    Images with the same 'original_filename' in their provenance are kept in the same split.
    """
    random.seed(seed)
    
    with open(merged_coco_path, 'r') as f:
        data = json.load(f)
        
    output_dir = Path(output_dir)
    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    test_dir = output_dir / "test"
    
    for d in [train_dir, val_dir, test_dir]:
        d.mkdir(parents=True, exist_ok=True)
        (d / "images").mkdir(exist_ok=True)
        
    # Group images by source "scene/video" based on original_filename
    groups = defaultdict(list)
    for img in data.get('images', []):
        prov = img.get('provenance', {})
        group_key = prov.get('original_filename', img['file_name'])
        # If it's a video frame, 'original_filename' will be the video name. 
        # If it's just an image, it will group by its own filename (random split equivalent).
        groups[group_key].append(img)
        
    group_keys = list(groups.keys())
    random.shuffle(group_keys)
    
    total_keys = len(group_keys)
    train_end = int(total_keys * split_ratios[0])
    val_end = train_end + int(total_keys * split_ratios[1])
    
    train_keys = set(group_keys[:train_end])
    val_keys = set(group_keys[train_end:val_end])
    test_keys = set(group_keys[val_end:])
    
    splits = {
        "train": {"images": [], "annotations": [], "categories": data['categories']},
        "val": {"images": [], "annotations": [], "categories": data['categories']},
        "test": {"images": [], "annotations": [], "categories": data['categories']}
    }
    
    # Map image IDs to their assigned split
    img_id_to_split = {}
    
    # Process images and copy files
    merged_images_dir = Path(merged_coco_path).parent / "images"
    
    for key, imgs in groups.items():
        if key in train_keys:
            split_name = "train"
        elif key in val_keys:
            split_name = "val"
        else:
            split_name = "test"
            
        for img in imgs:
            splits[split_name]['images'].append(img)
            img_id_to_split[img['id']] = split_name
            
            src_img = merged_images_dir / img['file_name']
            dst_img = output_dir / split_name / "images" / img['file_name']
            if src_img.exists():
                shutil.copy2(src_img, dst_img)
                
    # Process annotations
    for ann in data.get('annotations', []):
        split_name = img_id_to_split.get(ann['image_id'])
        if split_name:
            splits[split_name]['annotations'].append(ann)
            
    # Save COCO JSONs
    for split_name in ["train", "val", "test"]:
        out_json = output_dir / split_name / "annotations.json"
        with open(out_json, 'w') as f:
            json.dump(splits[split_name], f, indent=4)
            
    print(f"[Split] Successfully split dataset into {len(splits['train']['images'])} train, {len(splits['val']['images'])} val, {len(splits['test']['images'])} test images.")
    return output_dir

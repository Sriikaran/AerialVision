import argparse
import json
import os
import random
from pathlib import Path
from sahi.slicing import slice_coco

def generate_hybrid_dataset(
    coco_path, image_dir, output_dir,
    slice_size=512, overlap=0.2, min_area=0.4,
    keep_negative_ratio=0.1, keep_full_images=True
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    sliced_img_dir = output_dir / "images"
    sliced_img_dir.mkdir(parents=True, exist_ok=True)
    
    sliced_json_path = output_dir / "sliced_coco.json"
    
    print(f"Slicing {coco_path} into {slice_size}x{slice_size} patches with overlap {overlap}...")
    
    slice_coco(
        coco_annotation_file_path=str(coco_path),
        image_dir=str(image_dir),
        output_coco_annotation_file_name="sliced",
        ignore_negative_samples=False,
        output_dir=str(output_dir),
        slice_height=slice_size,
        slice_width=slice_size,
        overlap_height_ratio=overlap,
        overlap_width_ratio=overlap,
        min_area_ratio=min_area,
        verbose=False
    )
    
    print("Loading sliced dataset to filter negative samples and merge...")
    with open(sliced_json_path, 'r') as f:
        sliced_coco = json.load(f)
        
    with open(coco_path, 'r') as f:
        orig_coco = json.load(f)
        
    # Map images to annotations
    img_to_anns = {img['id']: [] for img in sliced_coco.get('images', [])}
    for ann in sliced_coco.get('annotations', []):
        img_to_anns[ann['image_id']].append(ann)
        
    hybrid_images = []
    hybrid_annotations = []
    
    # 1. Filter Sliced Images
    kept_empty = 0
    kept_positive = 0
    for img in sliced_coco.get('images', []):
        anns = img_to_anns[img['id']]
        if len(anns) == 0:
            if random.random() <= keep_negative_ratio:
                hybrid_images.append(img)
                kept_empty += 1
            else:
                # Remove the actual image file to save disk space
                img_path = output_dir / img['file_name']
                if img_path.exists():
                    os.remove(img_path)
        else:
            hybrid_images.append(img)
            hybrid_annotations.extend(anns)
            kept_positive += 1
            
    print(f"Kept {kept_positive} positive slices and {kept_empty} negative slices. Dropped the rest.")
    
    # Move the remaining images into the 'images' subdirectory since slice_coco puts them in the root of output_dir sometimes depending on version
    # Actually, slice_coco creates an 'images' or just places them depending on args. Let's fix paths.
    for img in hybrid_images:
        old_path = output_dir / img['file_name']
        new_path = sliced_img_dir / Path(img['file_name']).name
        if old_path.exists() and old_path != new_path:
            os.rename(old_path, new_path)
        img['file_name'] = Path(img['file_name']).name

    # 2. Add Original Full Images (Hybrid)
    if keep_full_images:
        print("Adding original full images for global context via hardlinks...")
        max_img_id = max([img['id'] for img in sliced_coco.get('images', [{'id': 0}])]) 
        max_ann_id = max([ann['id'] for ann in sliced_coco.get('annotations', [{'id': 0}])]) 
        
        orig_img_map = {}
        for img in orig_coco.get('images', []):
            max_img_id += 1
            orig_img_map[img['id']] = max_img_id
            
            new_img = img.copy()
            new_img['id'] = max_img_id
            
            orig_img_path = Path(image_dir) / img['file_name']
            new_img_name = f"full_{Path(img['file_name']).name}"
            new_img_path = sliced_img_dir / new_img_name
            new_img['file_name'] = new_img_name
            
            if orig_img_path.exists() and not new_img_path.exists():
                try:
                    os.link(orig_img_path.absolute(), new_img_path.absolute())
                except OSError:
                    import shutil
                    shutil.copy2(orig_img_path, new_img_path)
            
            hybrid_images.append(new_img)
            
        for ann in orig_coco.get('annotations', []):
            max_ann_id += 1
            new_ann = ann.copy()
            new_ann['id'] = max_ann_id
            new_ann['image_id'] = orig_img_map[ann['image_id']]
            hybrid_annotations.append(new_ann)
            
    # Save hybrid dataset
    hybrid_coco = {
        "images": hybrid_images,
        "annotations": hybrid_annotations,
        "categories": orig_coco.get('categories', [])
    }
    
    hybrid_out = output_dir / "hybrid_train.json"
    with open(hybrid_out, 'w') as f:
        json.dump(hybrid_coco, f)
        
    print(f"\nHybrid dataset successfully saved to {hybrid_out}")
    print(f"Total Hybrid Images: {len(hybrid_images)}")
    print(f"Total Hybrid Annotations: {len(hybrid_annotations)}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--coco_path', type=str, required=True)
    parser.add_argument('--image_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    args = parser.parse_args()
    
    generate_hybrid_dataset(args.coco_path, args.image_dir, args.output_dir)

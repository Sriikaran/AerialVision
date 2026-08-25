import json
import shutil
from pathlib import Path

def merge_datasets(coco_json_paths, input_images_dirs, output_coco_path, output_images_dir):
    """
    Merges multiple COCO format datasets into a single Master COCO dataset.
    - Remaps image and annotation IDs sequentially to prevent collisions.
    - Consolidates categories.
    - Copies images to a unified directory.
    """
    merged_data = {
        "images": [],
        "annotations": [],
        "categories": []
    }
    
    category_map = {} # Mapping from (name) -> new_category_id
    next_cat_id = 1
    next_img_id = 1
    next_ann_id = 1
    
    output_images_dir = Path(output_images_dir)
    output_images_dir.mkdir(parents=True, exist_ok=True)
    
    for json_path, img_dir in zip(coco_json_paths, input_images_dirs):
        img_dir = Path(img_dir)
        with open(json_path, 'r') as f:
            data = json.load(f)
            
        # 1. Map Categories
        local_cat_map = {}
        for cat in data.get('categories', []):
            if cat['name'] not in category_map:
                category_map[cat['name']] = next_cat_id
                merged_data['categories'].append({
                    "id": next_cat_id,
                    "name": cat['name'],
                    "supercategory": cat.get('supercategory', 'none')
                })
                next_cat_id += 1
            local_cat_map[cat['id']] = category_map[cat['name']]
            
        # 2. Map Images and Copy Files
        local_img_map = {}
        for img in data.get('images', []):
            old_id = img['id']
            new_id = next_img_id
            local_img_map[old_id] = new_id
            
            # Update image dict
            img['id'] = new_id
            
            # Copy file
            src_file = img_dir / img['file_name']
            
            # To avoid filename collisions, prepend the new ID
            new_filename = f"{new_id:06d}_{img['file_name']}"
            img['file_name'] = new_filename
            dst_file = output_images_dir / new_filename
            
            if src_file.exists():
                shutil.copy2(src_file, dst_file)
                merged_data['images'].append(img)
                next_img_id += 1
            else:
                print(f"[Merge WARNING] Source image not found: {src_file}")
                
        # 3. Map Annotations
        for ann in data.get('annotations', []):
            if ann['image_id'] not in local_img_map:
                continue
                
            ann['id'] = next_ann_id
            ann['image_id'] = local_img_map[ann['image_id']]
            ann['category_id'] = local_cat_map[ann['category_id']]
            merged_data['annotations'].append(ann)
            next_ann_id += 1
            
    with open(output_coco_path, 'w') as f:
        json.dump(merged_data, f, indent=4)
        
    print(f"[Merge] Successfully merged {len(coco_json_paths)} datasets.")
    print(f"[Merge] Total Images: {len(merged_data['images'])}, Total Annotations: {len(merged_data['annotations'])}")
    return output_coco_path

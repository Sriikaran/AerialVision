import json

def remove_invalid_boxes(coco_json_path):
    """
    Removes boxes that are outside image dimensions, have negative coordinates,
    or are too tiny (e.g., area < 4 or width/height <= 1).
    """
    with open(coco_json_path, 'r') as f:
        data = json.load(f)
        
    image_dict = {img['id']: img for img in data.get('images', [])}
    
    valid_annotations = []
    removed_count = 0
    
    for ann in data.get('annotations', []):
        img_id = ann['image_id']
        if img_id not in image_dict:
            removed_count += 1
            continue
            
        img_w = image_dict[img_id]['width']
        img_h = image_dict[img_id]['height']
        
        x_min, y_min, w, h = ann['bbox']
        
        # Invalid conditions
        if w <= 1 or h <= 1:
            removed_count += 1
            continue
        if x_min < 0 or y_min < 0:
            # Fix minor out-of-bounds instead of removing?
            # User says: "Removes boxes outside image dimensions, negative coordinates, and tiny broken boxes."
            removed_count += 1
            continue
        if (x_min + w) > img_w or (y_min + h) > img_h:
            removed_count += 1
            continue
            
        valid_annotations.append(ann)
        
    data['annotations'] = valid_annotations
    
    with open(coco_json_path, 'w') as f:
        json.dump(data, f, indent=4)
        
    print(f"[Cleaning] Invalid Boxes Removed: {removed_count}")
    return removed_count

import json

def remove_empty_annotations(coco_json_path):
    """
    Purges images that contain no bounding boxes after previous cleaning steps.
    """
    with open(coco_json_path, 'r') as f:
        data = json.load(f)
        
    annotated_image_ids = set([ann['image_id'] for ann in data.get('annotations', [])])
    
    valid_images = [img for img in data.get('images', []) if img['id'] in annotated_image_ids]
    removed_count = len(data.get('images', [])) - len(valid_images)
    
    data['images'] = valid_images
    
    with open(coco_json_path, 'w') as f:
        json.dump(data, f, indent=4)
        
    print(f"[Cleaning] Empty Images Removed: {removed_count}")
    return removed_count

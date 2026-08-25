import json
import random
from collections import defaultdict
from pathlib import Path

def balance_classes_nondestructive(coco_json_path, max_instances_per_class=None):
    """
    Non-destructive balancing hook.
    Generates a sub-sampled COCO JSON where over-represented classes
    are capped at max_instances_per_class, without deleting images.
    If an image contains multiple objects, it is kept.
    """
    if max_instances_per_class is None:
        return coco_json_path
        
    with open(coco_json_path, 'r') as f:
        data = json.load(f)
        
    cat_counts = defaultdict(int)
    valid_annotations = []
    
    # We shuffle to ensure random selection of instances
    annotations = data.get('annotations', [])
    random.seed(42)
    random.shuffle(annotations)
    
    for ann in annotations:
        cat_id = ann['category_id']
        if cat_counts[cat_id] < max_instances_per_class:
            valid_annotations.append(ann)
            cat_counts[cat_id] += 1
            
    # Which images are still needed?
    needed_image_ids = set([a['image_id'] for a in valid_annotations])
    valid_images = [img for img in data.get('images', []) if img['id'] in needed_image_ids]
    
    data['images'] = valid_images
    data['annotations'] = valid_annotations
    
    out_path = Path(coco_json_path).parent / "annotations_balanced.json"
    with open(out_path, 'w') as f:
        json.dump(data, f, indent=4)
        
    print(f"[Balancing] Generated balanced annotations at {out_path}")
    print(f"[Balancing] New class distribution: {dict(cat_counts)}")
    
    return str(out_path)

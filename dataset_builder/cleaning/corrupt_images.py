import cv2
import json
from pathlib import Path
from PIL import Image

def remove_corrupt_images(coco_json_path, images_dir):
    """
    Checks all images referenced in COCO JSON for corruption.
    Removes them from the COCO dict if they are corrupt or missing.
    """
    with open(coco_json_path, 'r') as f:
        data = json.load(f)
        
    images_dir = Path(images_dir)
    valid_images = []
    removed_count = 0
    valid_image_ids = set()
    
    for img in data.get('images', []):
        img_path = images_dir / img['file_name']
        if not img_path.exists():
            removed_count += 1
            continue
            
        try:
            # Try loading with PIL
            with Image.open(img_path) as pil_img:
                pil_img.verify()
            
            # Try loading with OpenCV
            cv_img = cv2.imread(str(img_path))
            if cv_img is None:
                removed_count += 1
                continue
                
            valid_images.append(img)
            valid_image_ids.add(img['id'])
        except Exception:
            removed_count += 1
            
    # Filter annotations
    valid_annotations = [a for a in data.get('annotations', []) if a['image_id'] in valid_image_ids]
    ann_removed = len(data.get('annotations', [])) - len(valid_annotations)
    
    data['images'] = valid_images
    data['annotations'] = valid_annotations
    
    with open(coco_json_path, 'w') as f:
        json.dump(data, f, indent=4)
        
    print(f"[Cleaning] Corrupt Images Removed: {removed_count} images, {ann_removed} orphaned annotations.")
    return removed_count

import json
from pathlib import Path

def export_to_single_class(input_coco_path, output_coco_path, class_name="Aerial Object"):
    """
    Exports a multi-class COCO JSON into a single-class COCO JSON.
    All bounding boxes are preserved but their category_id is set to 1.
    """
    with open(input_coco_path, 'r') as f:
        data = json.load(f)
        
    data['categories'] = [{
        "id": 1,
        "name": class_name,
        "supercategory": "none"
    }]
    
    for ann in data.get('annotations', []):
        ann['category_id'] = 1
        
    output_coco_path = Path(output_coco_path)
    output_coco_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_coco_path, 'w') as f:
        json.dump(data, f, indent=4)
        
    print(f"[Export] Generated single-class ({class_name}) COCO at {output_coco_path}")
    return str(output_coco_path)

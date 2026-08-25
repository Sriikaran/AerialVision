import json
import datetime
from pathlib import Path

__version__ = "1.0.0"

def normalize_coco(dataset_config, input_coco_path, output_coco_path):
    """
    Normalizes a COCO dataset:
    - Remaps categories according to taxonomy_mapping without collapsing to a single class.
    - Adds provenance to images and annotations.
    """
    dataset_id = dataset_config['id']
    taxonomy_mapping = dataset_config.get('taxonomy_mapping', {})
    
    with open(input_coco_path, 'r') as f:
        data = json.load(f)
        
    original_categories = {cat['id']: cat['name'] for cat in data.get('categories', [])}
    
    # Create new category mapping
    new_categories = []
    # Find unique target categories
    target_cats = set([v for v in taxonomy_mapping.values() if v is not None])
    
    cat_name_to_new_id = {}
    for idx, target_cat in enumerate(sorted(list(target_cats)), start=1):
        cat_name_to_new_id[target_cat] = idx
        new_categories.append({"id": idx, "name": target_cat, "supercategory": "Aerial Object"})
        
    # Process images for provenance
    for img in data.get('images', []):
        img['provenance'] = {
            "source_dataset": dataset_id,
            "original_filename": img.get('file_name', ''),
            "conversion_date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "tool_version": f"coco_normalizer_v{__version__}"
        }
        
    # Process annotations
    new_annotations = []
    for ann in data.get('annotations', []):
        orig_cat_id = ann.get('category_id')
        orig_cat_name = original_categories.get(orig_cat_id, "unknown")
        
        target_cat_name = taxonomy_mapping.get(orig_cat_name)
        if target_cat_name is None:
            continue # Drop annotations mapping to None
            
        new_cat_id = cat_name_to_new_id[target_cat_name]
        
        # Add provenance to annotation
        ann['provenance'] = {
            "original_annotation_id": ann.get('id'),
            "original_class": orig_cat_name
        }
        
        ann['category_id'] = new_cat_id
        new_annotations.append(ann)
        
    data['categories'] = new_categories
    data['annotations'] = new_annotations
    
    with open(output_coco_path, 'w') as f:
        json.dump(data, f, indent=4)
        
    print(f"[{dataset_id}] Normalized COCO dataset saved to {output_coco_path}")
    return output_coco_path

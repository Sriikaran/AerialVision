import json
import random

def create_mini_dataset():
    with open('data/master_dataset/test.json', 'r') as f:
        coco = json.load(f)
        
    random.seed(42) # Reproducibility
    
    # 1. Sample 100 random images
    all_images = coco['images']
    sampled_images = random.sample(all_images, 100)
    sampled_image_ids = {img['id'] for img in sampled_images}
    
    # 2. Filter annotations
    sampled_annotations = [ann for ann in coco['annotations'] if ann['image_id'] in sampled_image_ids]
    
    # 3. Modify categories to be purely Aerial Object
    for ann in sampled_annotations:
        ann['category_id'] = 0 # Aerial Object
        
    mini_coco = {
        'images': sampled_images,
        'annotations': sampled_annotations,
        'categories': [{'id': 0, 'name': 'Aerial Object'}]
    }
    
    with open('data/master_dataset/test_mini.json', 'w') as f:
        json.dump(mini_coco, f)
        
    print(f"Created test_mini.json with {len(sampled_images)} images and {len(sampled_annotations)} annotations.")

if __name__ == '__main__':
    create_mini_dataset()

import json
import cv2
import imagehash
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from pathlib import Path
import hashlib

def remove_duplicates(coco_json_path, images_dir):
    """
    3-Stage Duplicate Removal:
    1. Exact (SHA256)
    2. Perceptual (pHash)
    3. Near Duplicate (SSIM)
    """
    with open(coco_json_path, 'r') as f:
        data = json.load(f)
        
    images_dir = Path(images_dir)
    
    unique_images = []
    seen_sha256 = set()
    seen_phash = set()
    
    # We will keep a list of accepted images' gray frames for SSIM
    accepted_gray_frames = []
    
    removed_stage1 = 0
    removed_stage2 = 0
    removed_stage3 = 0
    
    valid_image_ids = set()
    
    for img in data.get('images', []):
        img_path = images_dir / img['file_name']
        if not img_path.exists():
            continue
            
        # Stage 1: Exact
        with open(img_path, 'rb') as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()
            
        if file_hash in seen_sha256:
            removed_stage1 += 1
            continue
            
        # Stage 2: Perceptual (pHash)
        cv_img = cv2.imread(str(img_path))
        if cv_img is None:
            continue
            
        pil_img = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))
        p_hash = str(imagehash.phash(pil_img))
        
        if p_hash in seen_phash:
            removed_stage2 += 1
            continue
            
        # Stage 3: SSIM (Near Duplicate)
        gray_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        gray_img_resized = cv2.resize(gray_img, (64, 64)) # Resize for fast SSIM comparison
        
        is_dup = False
        for accepted in accepted_gray_frames[-500:]: # Only compare against last 500 to avoid O(N^2) explosion
            score, _ = ssim(gray_img_resized, accepted, full=True)
            if score > 0.95:
                is_dup = True
                break
                
        if is_dup:
            removed_stage3 += 1
            continue
            
        # Passed all checks
        seen_sha256.add(file_hash)
        seen_phash.add(p_hash)
        accepted_gray_frames.append(gray_img_resized)
        
        unique_images.append(img)
        valid_image_ids.add(img['id'])
        
    # Clean up annotations
    valid_annotations = [a for a in data.get('annotations', []) if a['image_id'] in valid_image_ids]
    
    data['images'] = unique_images
    data['annotations'] = valid_annotations
    
    with open(coco_json_path, 'w') as f:
        json.dump(data, f, indent=4)
        
    print(f"[Duplicate Removal] Exact: {removed_stage1}, Perceptual: {removed_stage2}, Near Dup: {removed_stage3}")
    return removed_stage1, removed_stage2, removed_stage3

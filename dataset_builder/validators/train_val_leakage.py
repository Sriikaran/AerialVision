import json
import cv2
import imagehash
from PIL import Image
from pathlib import Path
from tqdm import tqdm

def check_leakage(split_dir):
    """
    Checks for data leakage between train, val, and test splits using perceptual hashing.
    Returns True if NO leakage is detected, False otherwise.
    """
    split_dir = Path(split_dir)
    
    splits = ["train", "val", "test"]
    hashes = {s: set() for s in splits}
    
    print("[Leakage Validator] Computing perceptual hashes for all splits...")
    
    for split in splits:
        json_path = split_dir / split / "annotations.json"
        img_dir = split_dir / split / "images"
        
        if not json_path.exists():
            continue
            
        with open(json_path, 'r') as f:
            data = json.load(f)
            
        for img in data.get('images', []):
            img_path = img_dir / img['file_name']
            if img_path.exists():
                cv_img = cv2.imread(str(img_path))
                if cv_img is not None:
                    pil_img = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))
                    h = str(imagehash.phash(pil_img))
                    hashes[split].add(h)
                    
    # Check intersections
    leakage = False
    
    train_val_overlap = hashes["train"].intersection(hashes["val"])
    train_test_overlap = hashes["train"].intersection(hashes["test"])
    val_test_overlap = hashes["val"].intersection(hashes["test"])
    
    if len(train_val_overlap) > 0:
        print(f"[Leakage ERROR] Detected {len(train_val_overlap)} identical images between Train and Val.")
        leakage = True
        
    if len(train_test_overlap) > 0:
        print(f"[Leakage ERROR] Detected {len(train_test_overlap)} identical images between Train and Test.")
        leakage = True
        
    if len(val_test_overlap) > 0:
        print(f"[Leakage ERROR] Detected {len(val_test_overlap)} identical images between Val and Test.")
        leakage = True
        
    if not leakage:
        print("[Leakage Validator] PASS: No data leakage detected between splits.")
        
    return not leakage

import cv2
import numpy as np
from pathlib import Path
import json

def analyze_image_quality(images_dir, sample_size=1000):
    """
    Computes image quality metrics on a sample of images.
    Metrics: resolution, brightness, contrast, blur score, aspect ratio.
    """
    images_dir = Path(images_dir)
    image_paths = list(images_dir.glob("*.*"))
    
    # Limit sample size for performance
    if len(image_paths) > sample_size:
        import random
        random.seed(42)
        image_paths = random.sample(image_paths, sample_size)
        
    stats = {
        "resolutions": [],
        "aspect_ratios": [],
        "brightness": [],
        "contrast": [],
        "blur_scores": []
    }
    
    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            continue
            
        h, w = img.shape[:2]
        stats["resolutions"].append((w, h))
        stats["aspect_ratios"].append(round(w / h, 2) if h > 0 else 0)
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Brightness (mean pixel intensity)
        stats["brightness"].append(np.mean(gray))
        
        # Contrast (RMS contrast)
        stats["contrast"].append(np.std(gray))
        
        # Blur Score (Variance of Laplacian)
        stats["blur_scores"].append(cv2.Laplacian(gray, cv2.CV_64F).var())
        
    summary = {
        "samples_analyzed": len(stats["resolutions"]),
        "avg_width": np.mean([r[0] for r in stats["resolutions"]]) if stats["resolutions"] else 0,
        "avg_height": np.mean([r[1] for r in stats["resolutions"]]) if stats["resolutions"] else 0,
        "avg_aspect_ratio": np.mean(stats["aspect_ratios"]) if stats["aspect_ratios"] else 0,
        "avg_brightness": np.mean(stats["brightness"]) if stats["brightness"] else 0,
        "avg_contrast": np.mean(stats["contrast"]) if stats["contrast"] else 0,
        "avg_blur_score": np.mean(stats["blur_scores"]) if stats["blur_scores"] else 0
    }
    
    print("[Quality Validator] Image Quality Summary:")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.2f}")
        else:
            print(f"  {k}: {v}")
            
    return summary

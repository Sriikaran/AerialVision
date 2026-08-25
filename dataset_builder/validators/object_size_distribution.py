import json
import matplotlib.pyplot as plt
from pathlib import Path

def generate_size_distribution(coco_json_paths, output_img_path):
    """
    Computes object size distribution across multiple COCO JSONs.
    Categorizes bounding box areas and saves a histogram plot.
    """
    areas = []
    
    for path in coco_json_paths:
        if not Path(path).exists():
            continue
            
        with open(path, 'r') as f:
            data = json.load(f)
            
        for ann in data.get('annotations', []):
            area = ann.get('area')
            if area is None:
                _, _, w, h = ann['bbox']
                area = w * h
            areas.append(area)
            
    # Categories based on area (pixels^2)
    # COCO standard: small < 32^2 (1024), medium < 96^2 (9216), large > 96^2
    # Our aerial taxonomy: Tiny < 16^2 (256), Small < 32^2 (1024), Medium < 96^2 (9216), Large < 150^2 (22500), Huge >= 22500
    
    counts = {
        "Tiny (< 256)": 0,
        "Small (< 1024)": 0,
        "Medium (< 9216)": 0,
        "Large (< 22500)": 0,
        "Huge (>= 22500)": 0
    }
    
    for area in areas:
        if area < 256:
            counts["Tiny (< 256)"] += 1
        elif area < 1024:
            counts["Small (< 1024)"] += 1
        elif area < 9216:
            counts["Medium (< 9216)"] += 1
        elif area < 22500:
            counts["Large (< 22500)"] += 1
        else:
            counts["Huge (>= 22500)"] += 1
            
    # Generate Plot
    plt.figure(figsize=(10, 6))
    bars = plt.bar(counts.keys(), counts.values(), color=['red', 'orange', 'blue', 'green', 'purple'])
    plt.title('Object Size Distribution')
    plt.xlabel('Size Category (Area in px²)')
    plt.ylabel('Number of Objects')
    
    # Add counts on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 10, int(yval), ha='center', va='bottom')
        
    plt.tight_layout()
    Path(output_img_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_img_path)
    plt.close()
    
    print(f"[Size Validator] Histogram saved to {output_img_path}")
    print(f"[Size Validator] Distribution: {counts}")
    
    return counts

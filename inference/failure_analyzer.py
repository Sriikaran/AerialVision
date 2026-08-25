import json
import os
import numpy as np

def analyze_failures(cfg, confidence_threshold=0.2):
    print("--- Running Failure Analysis ---")
    
    gt_path = os.path.join(cfg["output_dir"], "confidence_calibration", "gt_unified.json")
    preds_path = os.path.join(cfg["output_dir"], "confidence_calibration", f"preds_{confidence_threshold:.2f}.json")
    
    if not os.path.exists(gt_path) or not os.path.exists(preds_path):
        print(f"Missing GT or Preds for failure analysis. Please run confidence analyzer first.")
        return
        
    with open(gt_path, "r") as f:
        dataset = json.load(f)
        
    with open(preds_path, "r") as f:
        preds = json.load(f)
        
    # Group predictions by image_id
    preds_by_img = {}
    for p in preds:
        img_id = p["image_id"]
        if img_id not in preds_by_img:
            preds_by_img[img_id] = []
        preds_by_img[img_id].append(p)
        
    # Ground truth annotations
    gt_anns = dataset["annotations"]
    
    missed_objects = []
    detected_objects = []
    
    def calculate_iou(boxA, boxB):
        # box: [x, y, w, h]
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
        yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        if interArea == 0:
            return 0.0
            
        boxAArea = boxA[2] * boxA[3]
        boxBArea = boxB[2] * boxB[3]
        iou = interArea / float(boxAArea + boxBArea - interArea)
        return iou

    for ann in gt_anns:
        img_id = ann["image_id"]
        gt_box = ann["bbox"]
        
        area = gt_box[2] * gt_box[3]
        matched = False
        
        if img_id in preds_by_img:
            for p in preds_by_img[img_id]:
                if calculate_iou(gt_box, p["bbox"]) > 0.3:
                    matched = True
                    break
                    
        if matched:
            detected_objects.append({"area": area, "id": ann["id"]})
        else:
            missed_objects.append({"area": area, "id": ann["id"]})
            
    # Calculate statistics
    total_missed = len(missed_objects)
    total_detected = len(detected_objects)
    
    missed_areas = [obj["area"] for obj in missed_objects]
    detected_areas = [obj["area"] for obj in detected_objects]
    
    report_md = "# Failure Analysis Report\n\n"
    report_md += f"Analysis conducted with confidence threshold = {confidence_threshold:.2f}\n\n"
    
    report_md += f"- **Total Objects**: {total_missed + total_detected}\n"
    report_md += f"- **Detected Objects**: {total_detected}\n"
    report_md += f"- **Missed Objects**: {total_missed}\n\n"
    
    if missed_areas:
        report_md += "## Missed Objects by Area\n"
        
        bins = [(0, 100), (100, 500), (500, 1024), (1024, 4096), (4096, float('inf'))]
        bin_labels = ["Tiny (0-100)", "Small (100-500)", "Medium-Small (500-1024)", "Medium (1024-4096)", "Large (>4096)"]
        
        report_md += "| Area Bin | Missed | Detected | Miss Rate |\n"
        report_md += "|---|---|---|---|\n"
        
        for b, label in zip(bins, bin_labels):
            m_count = sum(1 for a in missed_areas if b[0] <= a < b[1])
            d_count = sum(1 for a in detected_areas if b[0] <= a < b[1])
            total = m_count + d_count
            miss_rate = m_count / total if total > 0 else 0
            
            report_md += f"| {label} | {m_count} | {d_count} | {miss_rate:.2%} |\n"
            
    out_dir = os.path.join(cfg["output_dir"], "failure_analysis")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "FAILURE_ANALYSIS.md"), "w") as f:
        f.write(report_md)
        
    print(f"Failure analysis saved to {out_dir}")

if __name__ == "__main__":
    from inference.config import CONFIG
    analyze_failures(CONFIG)

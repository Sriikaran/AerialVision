import os
import json
import torch
import numpy as np

from inference.config import CONFIG
from inference.inference_engine import AdvancedInferenceEngine
from inference.benchmark_search import evaluate_predictions

def run_confidence_calibration(cfg, thresholds=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]):
    print("--- Running Confidence Calibration ---")
    
    out_dir = os.path.join(cfg["output_dir"], "confidence_calibration")
    os.makedirs(out_dir, exist_ok=True)
    
    # Init engine with a baseline config (use_sahi=False to speed it up if desired, or SAHI if specified)
    engine = AdvancedInferenceEngine(cfg)
    
    with open(cfg["test_json"], "r") as f:
        dataset = json.load(f)
        
    images = dataset["images"]
    
    # We must unify GT classes to 0
    unified_categories = [{"id": 0, "name": "Aerial Object"}]
    valid_image_ids = set([img["id"] for img in images])
    unified_annotations = []
    for a in dataset["annotations"]:
        if a["image_id"] in valid_image_ids:
            new_a = a.copy()
            new_a["category_id"] = 0
            unified_annotations.append(new_a)
            
    unified_gt = {
        "images": images,
        "annotations": unified_annotations,
        "categories": unified_categories
    }
    
    gt_path = os.path.join(out_dir, "gt_unified.json")
    with open(gt_path, "w") as f:
        json.dump(unified_gt, f)

    # We can run inference once with lowest threshold (0.001) and then filter the predictions
    # for each threshold to save time!
    cfg["confidence_threshold"] = 0.001
    engine.cfg = cfg
    if engine.sahi_model:
        engine.sahi_model.confidence_threshold = 0.001
        
    all_raw_preds = {}
    for img_info in images:
        img_path = os.path.join(cfg["model_config"].split('/')[0], "data/master_dataset", img_info["file_name"])
        preds = engine.predict_image(img_path)
        all_raw_preds[img_info["id"]] = preds
        
    report_md = "# Confidence Calibration Report\n\n"
    report_md += "| Threshold | mAP50-95 | mAP50 | AP_small | Recall_100_max | Recall_small | Total Predictions (FP proxy) |\n"
    report_md += "|---|---|---|---|---|---|---|\n"
    
    for thresh in thresholds:
        print(f"Evaluating Threshold: {thresh}")
        
        coco_predictions = []
        total_preds = 0
        for img_id, preds in all_raw_preds.items():
            for p in preds:
                if p.score.value >= thresh:
                    w = p.bbox.maxx - p.bbox.minx
                    h = p.bbox.maxy - p.bbox.miny
                    coco_predictions.append({
                        "image_id": img_id,
                        "category_id": 0,
                        "bbox": [p.bbox.minx, p.bbox.miny, w, h],
                        "score": p.score.value
                    })
                    total_preds += 1
                    
        pred_path = os.path.join(out_dir, f"preds_{thresh:.2f}.json")
        with open(pred_path, "w") as f:
            json.dump(coco_predictions, f)
            
        try:
            metrics = evaluate_predictions(gt_path, pred_path, out_dir)
            report_md += f"| {thresh} | {metrics['mAP50-95']:.4f} | {metrics['mAP50']:.4f} | {metrics['AP_small']:.4f} | {metrics['Recall_100_max']:.4f} | {metrics['Recall_small']:.4f} | {total_preds} |\n"
        except Exception as e:
            report_md += f"| {thresh} | Error | Error | Error | Error | Error | {total_preds} |\n"
            print(f"Error evaluating threshold {thresh}: {e}")
            
    with open(os.path.join(out_dir, "CONFIDENCE_ANALYSIS.md"), "w") as f:
        f.write(report_md)

if __name__ == "__main__":
    c = dict(CONFIG)
    # Using baseline settings for the calibration
    c["use_sahi"] = False
    c["use_tta"] = False
    
    run_confidence_calibration(c)

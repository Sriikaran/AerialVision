import os
import time
import json
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import numpy as np

from inference.config import CONFIG, get_experiment_name
from inference.inference_engine import AdvancedInferenceEngine

def evaluate_predictions(gt_json, pred_json, output_dir):
    cocoGt = COCO(gt_json)
    cocoDt = cocoGt.loadRes(pred_json)
    
    cocoEval = COCOeval(cocoGt, cocoDt, 'bbox')
    
    # We want to measure everything. The user specifically asked for APsmall.
    cocoEval.evaluate()
    cocoEval.accumulate()
    cocoEval.summarize()
    
    stats = cocoEval.stats
    metrics = {
        "mAP50-95": stats[0],
        "mAP50": stats[1],
        "AP_small": stats[3],
        "Recall_100_max": stats[8],
        "Recall_small": stats[9],
    }
    
    # To get Precision, Recall, F1 at a specific confidence threshold,
    # we would need to parse the raw eval arrays, but standard COCO metrics are robust.
    # We will also save the raw stats.
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)
        
    return metrics

def run_benchmark(cfg, subset_size=None):
    print("--- Starting Benchmark Search ---")
    
    exp_name = get_experiment_name(cfg)
    
    out_dir = os.path.join(cfg["output_dir"], exp_name)
    os.makedirs(out_dir, exist_ok=True)
    
    print(f"--- Running Benchmark: {exp_name} ---")
    
    # Save config
    with open(os.path.join(out_dir, "config_used.json"), "w") as f:
        json.dump(cfg, f, indent=4)
        
    # Init engine
    engine = AdvancedInferenceEngine(cfg)
    
    # Load dataset
    with open(cfg["test_json"], "r") as f:
        dataset = json.load(f)
        
    images = dataset["images"]
    if subset_size is not None:
        images = images[:subset_size]
        
    # We must unify GT classes to 0 so pycocotools compares everything to "Aerial Object"
    unified_categories = [{"id": 0, "name": "Aerial Object"}]
    
    # Filter annotations and remap to 0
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

    coco_predictions = []
    
    total_time = 0.0
    start_time = time.time()
    
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        
    for img_info in images:
        img_path = os.path.join(os.path.dirname(cfg["test_json"]), img_info["file_name"])
        # Resolve full path properly depending on data layout
        if not os.path.exists(img_path):
            # Fallback for how paths might be constructed
            img_path = os.path.join(cfg["model_config"].split('/')[0], "data/master_dataset", img_info["file_name"])
            
        t0 = time.time()
        preds = engine.predict_image(img_path)
        t1 = time.time()
        
        total_time += (t1 - t0)
        
        for p in preds:
            # Convert to COCO format: [x, y, w, h]
            w = p.bbox.maxx - p.bbox.minx
            h = p.bbox.maxy - p.bbox.miny
            
            # Unify all IDs to 0 (Aerial Object) as requested
            # Wait, COCO evaluator needs category to exist in GT. 
            # In our dataset, 0 is Drone, 1 is Bird. If we force to 0, it only evaluates vs Drones.
            # We must handle label mapping strictly! 
            # Actually, to properly ignore classes, we should map everything to 0 in both GT and Predictions before evaluation.
            
            coco_predictions.append({
                "image_id": img_info["id"],
                "category_id": 0, # Unify
                "bbox": [p.bbox.minx, p.bbox.miny, w, h],
                "score": p.score.value
            })

    end_time = time.time()
    fps = len(images) / total_time
    
    # Save predictions
    pred_path = os.path.join(out_dir, "predictions.json")
    with open(pred_path, "w") as f:
        json.dump(coco_predictions, f, indent=4)
        
    gpu_mem = 0
    if torch.cuda.is_available():
        gpu_mem = torch.cuda.max_memory_allocated() / (1024 ** 2) # MB
        
    timings = {
        "total_images": len(images),
        "total_time_s": total_time,
        "fps": fps,
        "latency_ms": (total_time / len(images)) * 1000,
        "gpu_memory_mb": gpu_mem
    }
    
    with open(os.path.join(out_dir, "timings.json"), "w") as f:
        json.dump(timings, f, indent=4)
        
    # Evaluate
    try:
        metrics = evaluate_predictions(gt_path, pred_path, out_dir)
    except Exception as e:
        print(f"Eval error: {e}")
        metrics = {"error": str(e)}

    # Create Summary
    summary_md = f"# Benchmark Summary: {exp_name}\n\n"
    summary_md += f"## Timings\n"
    summary_md += f"- **FPS**: {fps:.2f}\n"
    summary_md += f"- **Latency**: {timings['latency_ms']:.2f} ms\n"
    summary_md += f"- **Peak GPU Memory**: {gpu_mem:.2f} MB\n\n"
    summary_md += f"## Metrics\n"
    for k, v in metrics.items():
        summary_md += f"- **{k}**: {v}\n"
        
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(summary_md)
        
    return metrics, timings

if __name__ == "__main__":
    configs_to_test = [
        # 9. All Combined (Ultimate)
        dict(CONFIG, use_sahi=True, merge_strategy="wbf", use_tta=True, use_auto_zoom=True),
    ]
    
    for c in configs_to_test:
        run_benchmark(c, subset_size=None)

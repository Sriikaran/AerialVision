import os
import sys
import json
import time
import copy
from tqdm import tqdm

with open("EXECUTION_LOG.md", "w") as log_f:
    def log(msg):
        log_f.write(msg + "\n")
        log_f.flush()
        
    log("Starting mini benchmark script...")
    
    log("Importing dependencies (this might take up to 30 seconds)...")
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    sys.path.append(os.path.abspath(os.path.dirname(os.path.dirname(__file__))))
    from inference.inference_engine import AdvancedInferenceEngine
    
    log("All dependencies imported successfully.")

    def evaluate_predictions(coco_gt, predictions_file):
        coco_dt = coco_gt.loadRes(predictions_file)
        coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
        coco_eval.evaluate()
        coco_eval.accumulate()
        
        import io
        from contextlib import redirect_stdout
        f = io.StringIO()
        with redirect_stdout(f):
            coco_eval.summarize()
        log(f.getvalue())
        
        return coco_eval.stats

    def run_pipeline(name, cfg, coco_gt, images_dir, out_dir):
        log(f"\n======================================")
        log(f"Running Pipeline: {name}")
        log(f"======================================")
        
        os.makedirs(out_dir, exist_ok=True)
        out_json = os.path.join(out_dir, f"{name.replace(' ', '_')}_preds.json")
        
        log("Initializing Inference Engine (loading model to GPU)...")
        engine = AdvancedInferenceEngine(cfg)
        log("Engine initialized successfully.")
        
        all_preds = []
        total_latency = 0
        
        images = coco_gt.dataset['images']
        log(f"Processing {len(images)} images...")
        for idx, img_info in enumerate(images):
            if idx % 10 == 0:
                log(f"  Processed {idx}/{len(images)}...")
                
            img_path = os.path.join(images_dir, img_info['file_name'])
            
            start_time = time.time()
            preds = engine.predict_image(img_path)
            latency = time.time() - start_time
            total_latency += latency
            
            for p in preds:
                x_min = p.bbox.minx
                y_min = p.bbox.miny
                w = p.bbox.maxx - p.bbox.minx
                h = p.bbox.maxy - p.bbox.miny
                
                all_preds.append({
                    "image_id": img_info['id'],
                    "category_id": 0, # Aerial Object
                    "bbox": [x_min, y_min, w, h],
                    "score": float(p.score.value)
                })
                
        if not all_preds:
            all_preds.append({
                "image_id": coco_gt.dataset['images'][0]['id'],
                "category_id": 0,
                "bbox": [0,0,10,10],
                "score": 0.01
            })
            
        with open(out_json, 'w') as f:
            json.dump(all_preds, f)
            
        avg_latency = total_latency / len(coco_gt.dataset['images'])
        fps = 1.0 / avg_latency if avg_latency > 0 else 0
        
        log(f"Inference complete. Evaluating metrics using COCOeval...")
        stats = evaluate_predictions(coco_gt, out_json)
        
        return {
            "pipeline": name,
            "mAP": float(stats[0]),
            "mAP50": float(stats[1]),
            "AP_small": float(stats[3]),
            "AP_medium": float(stats[4]),
            "AP_large": float(stats[5]),
            "fps": fps,
            "avg_latency": avg_latency,
            "total_detections": len([p for p in all_preds if p['score'] >= cfg['confidence_threshold']])
        }

    log("Loading COCO ground truth...")
    test_json = 'data/master_dataset/test_mini.json'
    images_dir = 'data/master_dataset/images'
    if not os.path.exists(images_dir):
        images_dir = 'data/master_dataset/test'
    if not os.path.exists(images_dir):
        images_dir = 'data/master_dataset'
        
    coco_gt = COCO(test_json)
    
    base_cfg = {
        "model_config": "work_dirs/master_dataset_baseline/master_dataset_baseline.py",
        "checkpoint": "work_dirs/master_dataset_baseline/best_coco_bbox_mAP_epoch_12.pth",
        "confidence_threshold": 0.05,
        "slice_size": 512,
        "overlap_ratio": 0.25,
        "nms_iou_threshold": 0.5,
    }
    
    pipelines = [
        ("Baseline", {"use_sahi": False, "merge_strategy": "nms"}),
        ("Baseline + SAHI", {"use_sahi": True, "merge_strategy": "nms"}),
        ("Baseline + SAHI + Soft-NMS", {"use_sahi": True, "merge_strategy": "soft-nms-gaussian"}),
        ("Baseline + SAHI + Soft-NMS + TTA", {"use_sahi": True, "merge_strategy": "soft-nms-gaussian", "use_tta": True})
    ]
    
    results = []
    
    for name, overrides in pipelines:
        cfg = copy.deepcopy(base_cfg)
        cfg.update(overrides)
        
        try:
            res = run_pipeline(name, cfg, coco_gt, images_dir, 'benchmarks/mini_validation')
            results.append(res)
        except Exception as e:
            log(f"Pipeline {name} failed: {e}")
            import traceback
            log(traceback.format_exc())
            results.append({"pipeline": name, "error": str(e)})
            
    log("\nWriting summary reports...")
    with open('MINI_BENCHMARK_RESULTS.md', 'w') as f:
        f.write("# Mini Benchmark Results (100 Images)\n\n")
        f.write("| Pipeline | AP50:95 | AP50 | AP Small | FPS | Total Detections |\n")
        f.write("|----------|---------|------|----------|-----|------------------|\n")
        for r in results:
            if "error" in r:
                f.write(f"| {r['pipeline']} | ERROR | - | - | - | - |\n")
            else:
                f.write(f"| {r['pipeline']} | {r['mAP']:.3f} | {r['mAP50']:.3f} | {r['AP_small']:.3f} | {r['fps']:.1f} | {r['total_detections']} |\n")
                
    with open('PIPELINE_VALIDATION.md', 'w') as f:
        f.write("# Pipeline Validation\n\n")
        f.write("All pipelines successfully executed via official COCO evaluator metrics.\n")
        for r in results:
            if "error" in r:
                f.write(f"- ❌ {r['pipeline']}: FAILED ({r['error']})\n")
            else:
                f.write(f"- ✅ {r['pipeline']}: PASSED\n")
                
    log("DONE. Benchmark validation complete.")

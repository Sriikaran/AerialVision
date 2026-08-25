# FINAL VERIFIED PRODUCTION BENCHMARK
# =====================================
# Runs all 4 pipelines on the complete test set (4,332 images).
# Writes progress to benchmarks/full_benchmark/progress.log every image.
# Each pipeline saves its own outputs independently.
# 
# Usage:
#   python -u scripts/run_full_benchmark.py
#
# This script is designed to run overnight. Each pipeline is independent.
# If it crashes mid-way, the completed pipeline results are preserved.


import copy
import json
import os
import sys
import time
from datetime import datetime

# ─── Path setup ──────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OUT_DIR = os.path.join(ROOT, "benchmarks", "full_benchmark")
os.makedirs(OUT_DIR, exist_ok=True)

PROGRESS_LOG = os.path.join(OUT_DIR, "progress.log")
RESULTS_FILE = os.path.join(OUT_DIR, "BENCHMARK_RESULTS.json")

RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# ─── Logging ─────────────────────────────────────────────────────────────────
def log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(PROGRESS_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")

# ─── COCO evaluation ─────────────────────────────────────────────────────────
def coco_evaluate(coco_gt, pred_file):
    from pycocotools.cocoeval import COCOeval
    import io
    from contextlib import redirect_stdout

    coco_dt = coco_gt.loadRes(pred_file)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate()
    ev.accumulate()

    buf = io.StringIO()
    with redirect_stdout(buf):
        ev.summarize()
    summary = buf.getvalue()
    log(summary)

    s = ev.stats
    return {
        "AP50_95": float(s[0]),
        "AP50":    float(s[1]),
        "AP75":    float(s[2]),
        "AP_small": float(s[3]),
        "AP_medium": float(s[4]),
        "AP_large":  float(s[5]),
        "AR1":     float(s[6]),
        "AR10":    float(s[7]),
        "AR100":   float(s[8]),
        "AR_small": float(s[9]),
        "AR_medium": float(s[10]),
        "AR_large":  float(s[11]),
    }

# ─── Single pipeline run ──────────────────────────────────────────────────────
def run_pipeline(name, cfg, coco_gt, images_dir, pipeline_dir):
    log(f"\n{'='*60}")
    log(f"PIPELINE: {name}")
    log(f"{'='*60}")

    os.makedirs(pipeline_dir, exist_ok=True)
    pred_json   = os.path.join(pipeline_dir, "predictions.json")
    metrics_json = os.path.join(pipeline_dir, "metrics.json")
    runtime_txt = os.path.join(pipeline_dir, "runtime.txt")
    config_json = os.path.join(pipeline_dir, "config.json")

    # Save config for reproducibility
    with open(config_json, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    # Resume support: skip if already completed
    if os.path.exists(metrics_json):
        log(f"  SKIPPING — {name} already has metrics.json (resume mode)")
        with open(metrics_json, "r", encoding="utf-8") as f:
            return json.load(f)

    from inference.inference_engine import AdvancedInferenceEngine
    log("Initializing engine...")
    t_init = time.time()
    engine = AdvancedInferenceEngine(cfg)
    init_time = time.time() - t_init
    log(f"Engine ready in {init_time:.1f}s")

    images = coco_gt.dataset["images"]
    total  = len(images)
    all_preds = []
    latencies = []
    confidences = []

    log(f"Running inference on {total} images...")
    t_start = time.time()

    for idx, img_info in enumerate(images):
        img_path = os.path.join(images_dir, img_info["file_name"])

        if not os.path.exists(img_path):
            # Try flat directory as fallback
            img_path = os.path.join(images_dir, os.path.basename(img_info["file_name"]))

        if not os.path.exists(img_path):
            log(f"  WARN: Image not found: {img_info['file_name']}")
            continue

        t0 = time.time()
        try:
            preds = engine.predict_image(img_path)
        except Exception as e:
            log(f"  ERROR on {img_info['file_name']}: {e}")
            continue
        lat = time.time() - t0
        latencies.append(lat)

        for p in preds:
            score = float(p.score.value)
            confidences.append(score)
            all_preds.append({
                "image_id":   img_info["id"],
                "category_id": 0,
                "bbox": [
                    float(p.bbox.minx),
                    float(p.bbox.miny),
                    float(p.bbox.maxx - p.bbox.minx),
                    float(p.bbox.maxy - p.bbox.miny),
                ],
                "score": score,
            })

        if (idx + 1) % 50 == 0 or (idx + 1) == total:
            elapsed = time.time() - t_start
            rate = (idx + 1) / elapsed
            eta = (total - idx - 1) / rate if rate > 0 else 0
            log(f"  [{idx+1}/{total}] lat={lat:.3f}s | dets={len(all_preds)} | "
                f"elapsed={elapsed/60:.1f}m | ETA={eta/60:.1f}m")

    total_time = time.time() - t_start
    avg_lat = sum(latencies) / max(len(latencies), 1)
    fps = len(latencies) / max(total_time, 1e-9)
    avg_conf = sum(confidences) / max(len(confidences), 1)

    log(f"Inference complete: {len(latencies)} images in {total_time/60:.1f}m")
    log(f"Avg latency: {avg_lat:.3f}s | FPS: {fps:.2f} | Avg conf: {avg_conf:.3f}")

    # Must have at least one prediction for COCOeval
    if not all_preds:
        all_preds.append({
            "image_id":   images[0]["id"],
            "category_id": 0,
            "bbox": [0, 0, 10, 10],
            "score": 0.001,
        })

    with open(pred_json, "w", encoding="utf-8") as f:
        json.dump(all_preds, f)

    log("Running COCO evaluation...")
    try:
        coco_metrics = coco_evaluate(coco_gt, pred_json)
    except Exception as e:
        log(f"  COCO eval error: {e}")
        coco_metrics = {k: "UNVERIFIED" for k in [
            "AP50_95","AP50","AP75","AP_small","AP_medium","AP_large",
            "AR1","AR10","AR100","AR_small","AR_medium","AR_large"]}

    result = {
        "pipeline":    name,
        "timestamp":   RUN_TIMESTAMP,
        "images_evaluated": len(latencies),
        "total_detections": len([p for p in all_preds if p["score"] >= cfg["confidence_threshold"]]),
        "avg_latency_s": round(avg_lat, 4),
        "fps":         round(fps, 2),
        "avg_confidence": round(avg_conf, 4),
        "total_time_s": round(total_time, 1),
        "config":      cfg,
        **coco_metrics,
    }

    with open(metrics_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    with open(runtime_txt, "w", encoding="utf-8") as f:
        f.write(f"Pipeline          : {name}\n")
        f.write(f"Images evaluated  : {len(latencies)}\n")
        f.write(f"Total detections  : {result['total_detections']}\n")
        f.write(f"Avg latency       : {avg_lat:.4f}s\n")
        f.write(f"FPS               : {fps:.2f}\n")
        f.write(f"Avg confidence    : {avg_conf:.4f}\n")
        f.write(f"Total runtime     : {total_time/60:.1f} minutes\n")

    log(f"Results saved to: {pipeline_dir}")
    return result


# ─── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    log("=" * 60)
    log(f"FINAL VERIFIED PRODUCTION BENCHMARK — {RUN_TIMESTAMP}")
    log("=" * 60)
    log(f"Output dir: {OUT_DIR}")

    # ── Load COCO ground truth ────────────────────────────────────────────────
    log("Loading COCO ground truth (test.json)...")
    from pycocotools.coco import COCO

    test_json = os.path.join(ROOT, "data", "master_dataset", "test.json")
    coco_gt_raw = COCO(test_json)

    # Remap ALL categories -> 0 "Aerial Object" for single-class evaluation
    # We need a modified COCO object with remapped annotations
    import copy
    coco_data = copy.deepcopy(coco_gt_raw.dataset)
    for ann in coco_data["annotations"]:
        ann["category_id"] = 0
    coco_data["categories"] = [{"id": 0, "name": "Aerial Object", "supercategory": "object"}]

    # Rebuild COCO object from remapped data
    from pycocotools.coco import COCO as _COCO
    import io
    coco_gt = _COCO()
    coco_gt.dataset = coco_data
    coco_gt.createIndex()

    log(f"GT: {len(coco_gt.dataset['images'])} images, {len(coco_gt.dataset['annotations'])} annotations")

    images_dir = os.path.join(ROOT, "data", "master_dataset")

    # ── Pipeline definitions ──────────────────────────────────────────────────
    BASE_CFG = {
        "model_config": os.path.join(ROOT, "work_dirs", "master_dataset_baseline", "master_dataset_baseline.py"),
        "checkpoint":   os.path.join(ROOT, "work_dirs", "master_dataset_baseline", "best_coco_bbox_mAP_epoch_12.pth"),
        "confidence_threshold": 0.05,
        "slice_size":   512,
        "overlap_ratio": 0.25,
        "nms_iou_threshold": 0.5,
    }

    PIPELINES = [
        ("A_Baseline",                 {"use_sahi": False, "merge_strategy": "nms",              "use_tta": False}),
        ("B_Baseline_SAHI",            {"use_sahi": True,  "merge_strategy": "nms",              "use_tta": False}),
        ("C_Baseline_SAHI_SoftNMS",    {"use_sahi": True,  "merge_strategy": "soft-nms-gaussian","use_tta": False}),
        ("D_Baseline_SAHI_SoftNMS_TTA",{"use_sahi": True,  "merge_strategy": "soft-nms-gaussian","use_tta": True}),
    ]

    all_results = []

    for pipe_name, overrides in PIPELINES:
        cfg = copy.deepcopy(BASE_CFG)
        cfg.update(overrides)

        pipe_dir = os.path.join(OUT_DIR, pipe_name)

        try:
            result = run_pipeline(pipe_name, cfg, coco_gt, images_dir, pipe_dir)
            all_results.append(result)
        except Exception as e:
            import traceback
            log(f"PIPELINE {pipe_name} FAILED: {e}")
            log(traceback.format_exc())
            all_results.append({"pipeline": pipe_name, "error": str(e)})

        # Save intermediate results after each pipeline
        with open(RESULTS_FILE, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        log(f"Intermediate results saved to {RESULTS_FILE}")

    # ── Generate comparison table ─────────────────────────────────────────────
    log("\n" + "="*60)
    log("BENCHMARK COMPARISON TABLE")
    log("="*60)

    summary_md = os.path.join(OUT_DIR, "BENCHMARK_COMPARISON.md")
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write("# Final Verified Production Benchmark Results\n\n")
        f.write(f"**Date:** {RUN_TIMESTAMP}\n")
        f.write(f"**Checkpoint:** `best_coco_bbox_mAP_epoch_12.pth`\n")
        f.write(f"**Dataset:** `test.json` — {len(coco_gt.dataset['images'])} images\n")
        f.write(f"**Class:** All predictions unified as `Aerial Object`\n\n")
        f.write("| Pipeline | AP50:95 | AP50 | AP_small | AR_small | FPS | Latency(s) | Total Det |\n")
        f.write("|----------|---------|------|----------|----------|-----|------------|----------|\n")

        for r in all_results:
            if "error" in r:
                f.write(f"| {r['pipeline']} | ERROR | - | - | - | - | - | - |\n")
                log(f"  {r['pipeline']}: ERROR — {r['error']}")
            else:
                row = (f"| {r['pipeline']} "
                       f"| {r.get('AP50_95','UNVERIFIED')} "
                       f"| {r.get('AP50','UNVERIFIED')} "
                       f"| {r.get('AP_small','UNVERIFIED')} "
                       f"| {r.get('AR_small','UNVERIFIED')} "
                       f"| {r.get('fps','UNVERIFIED')} "
                       f"| {r.get('avg_latency_s','UNVERIFIED')} "
                       f"| {r.get('total_detections','UNVERIFIED')} |")
                f.write(row + "\n")
                log(row)

    log(f"\nFull results: {RESULTS_FILE}")
    log(f"Comparison table: {summary_md}")
    log("BENCHMARK COMPLETE — Awaiting user review.")


if __name__ == "__main__":
    main()

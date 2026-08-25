"""
PRODUCTION DETECTOR — AERIAL OBJECT DETECTION
=============================================
Usage:
    python production_detector.py --source input.mp4 \
        --weights work_dirs/master_dataset_baseline/best_coco_bbox_mAP_epoch_12.pth \
        --mode production

All detections are unified into "Aerial Object" regardless of underlying class.
Outputs are automatically saved to outputs/run_TIMESTAMP/
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

# ─── Interpreter guard ────────────────────────────────────────────────────────
REQUIRED_PYTHON = r"C:\Users\srika\AppData\Local\Programs\Python\Python311\python.exe"

# ─── Output structure ─────────────────────────────────────────────────────────
def make_run_dir(base: str = "outputs") -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base, f"run_{ts}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


# ─── Annotation helpers ───────────────────────────────────────────────────────
LABEL_COLOR = (0, 200, 50)   # green
LABEL_TXT   = "Aerial Object"

def draw_detections(img, preds, conf_thresh=0.05):
    drawn = 0
    for p in preds:
        score = p.score.value
        if score < conf_thresh:
            continue
        x1 = int(p.bbox.minx)
        y1 = int(p.bbox.miny)
        x2 = int(p.bbox.maxx)
        y2 = int(p.bbox.maxy)
        cv2.rectangle(img, (x1, y1), (x2, y2), LABEL_COLOR, 2)
        label = f"{LABEL_TXT} {score*100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), LABEL_COLOR, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        drawn += 1
    return img, drawn


def preds_to_records(preds, image_id, conf_thresh=0.05):
    records = []
    for p in preds:
        score = p.score.value
        if score < conf_thresh:
            continue
        records.append({
            "image_id":    image_id,
            "category":    LABEL_TXT,
            "category_id": 0,
            "bbox_x1":     float(p.bbox.minx),
            "bbox_y1":     float(p.bbox.miny),
            "bbox_x2":     float(p.bbox.maxx),
            "bbox_y2":     float(p.bbox.maxy),
            "width":       float(p.bbox.maxx - p.bbox.minx),
            "height":      float(p.bbox.maxy - p.bbox.miny),
            "confidence":  float(score),
        })
    return records


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Production Detector — Aerial Object Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source",  required=True,  help="Path to image, video, or directory")
    parser.add_argument("--weights", required=True,  help="Path to checkpoint .pth")
    parser.add_argument("--config",  default=None,   help="Override config path (default: auto-detect from weights dir)")
    parser.add_argument("--mode",    default="production", choices=["production", "debug"],
                        help="production = SAHI + Soft-NMS. debug = Baseline only.")
    parser.add_argument("--conf",    type=float, default=0.15, help="Confidence threshold")
    parser.add_argument("--out",     default="outputs", help="Base output directory")
    parser.add_argument("--slice",   type=int,   default=512,  help="SAHI slice size")
    parser.add_argument("--overlap", type=float, default=0.25, help="SAHI overlap ratio")
    args = parser.parse_args()

    # ── Resolve config ────────────────────────────────────────────────────────
    if args.config is None:
        weight_dir = os.path.dirname(args.weights)
        # Find any .py config in weights directory
        candidates = list(Path(weight_dir).glob("*.py"))
        if not candidates:
            print(f"[ERROR] No .py config found in {weight_dir}. Use --config to specify.")
            sys.exit(1)
        config_path = str(candidates[0])
    else:
        config_path = args.config
    print(f"Config: {config_path}")
    print(f"Weights: {args.weights}")

    # ── Build engine config ───────────────────────────────────────────────────
    cfg = {
        "model_config":       config_path,
        "checkpoint":         args.weights,
        "confidence_threshold": args.conf,
        "slice_size":         args.slice,
        "overlap_ratio":      args.overlap,
        "nms_iou_threshold":  0.5,
        "use_sahi":           (args.mode == "production"),
        "merge_strategy":     "soft-nms-gaussian" if args.mode == "production" else "nms",
        "use_tta":            False,
        "use_auto_zoom":      False,
    }

    # ── Create run directory ──────────────────────────────────────────────────
    run_dir = make_run_dir(args.out)
    log_path = os.path.join(run_dir, "execution_log.txt")
    print(f"Output directory: {run_dir}")

    def log(msg):
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log(f"=== Production Detector Starting ===")
    log(f"Mode: {args.mode}")
    log(f"Source: {args.source}")
    log(f"Config: {config_path}")
    log(f"Weights: {args.weights}")
    log(f"Confidence threshold: {args.conf}")
    log(f"SAHI enabled: {cfg['use_sahi']}")
    log(f"Merge strategy: {cfg['merge_strategy']}")

    # ── Load engine ───────────────────────────────────────────────────────────
    log("Loading engine (torch + mmdet cold start may take ~50s)...")
    t_load = time.time()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from inference.inference_engine import AdvancedInferenceEngine
    engine = AdvancedInferenceEngine(cfg)
    load_time = time.time() - t_load
    log(f"Engine loaded in {load_time:.1f}s")

    # ── Gather inputs ─────────────────────────────────────────────────────────
    source = args.source
    is_video = source.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm'))
    is_dir   = os.path.isdir(source)
    img_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    all_records   = []
    all_stats     = {"total_images": 0, "total_detections": 0, "frames_processed": 0,
                     "avg_confidence": 0.0, "avg_latency_s": 0.0, "fps": 0.0}
    latencies     = []

    # ── VIDEO ─────────────────────────────────────────────────────────────────
    if is_video:
        log(f"Processing video: {source}")
        cap = cv2.VideoCapture(source)
        fps_in  = cap.get(cv2.CAP_PROP_FPS) or 25
        width   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        out_vid_path = os.path.join(run_dir, "annotated.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(out_vid_path, fourcc, fps_in, (width, height))

        frame_idx = 0
        confidences = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            from PIL import Image as PILImage
            pil_frame = PILImage.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            t0 = time.time()
            preds = engine._predict_standard(pil_frame)
            lat = time.time() - t0
            latencies.append(lat)

            frame, n = draw_detections(frame, preds, conf_thresh=args.conf)
            records = preds_to_records(preds, image_id=frame_idx, conf_thresh=args.conf)
            all_records.extend(records)
            confidences.extend([r["confidence"] for r in records])
            all_stats["total_detections"] += n

            writer.write(frame)
            frame_idx += 1

            if frame_idx % 30 == 0:
                log(f"  Frame {frame_idx}/{total_frames} | detections={n} | lat={lat:.3f}s")

        cap.release()
        writer.release()
        all_stats["frames_processed"] = frame_idx
        all_stats["total_images"] = frame_idx
        log(f"Video saved: {out_vid_path}")

        # Preview frame
        preview_path = os.path.join(run_dir, "preview.jpg")
        # Re-open last frame for preview
        cap2 = cv2.VideoCapture(source)
        cap2.set(cv2.CAP_PROP_POS_FRAMES, max(0, total_frames // 2))
        ret2, frame2 = cap2.read()
        if ret2:
            cv2.imwrite(preview_path, frame2)
        cap2.release()

    # ── DIRECTORY ─────────────────────────────────────────────────────────────
    elif is_dir or os.path.isfile(source):
        if is_dir:
            image_paths = [
                os.path.join(source, f) for f in os.listdir(source)
                if Path(f).suffix.lower() in img_exts
            ]
        else:
            image_paths = [source]

        log(f"Processing {len(image_paths)} image(s)...")
        confidences = []
        annotated_dir = os.path.join(run_dir, "annotated_images")
        os.makedirs(annotated_dir, exist_ok=True)

        for idx, img_path in enumerate(image_paths):
            img = cv2.imread(img_path)
            if img is None:
                log(f"  WARN: Could not read {img_path}")
                continue

            t0 = time.time()
            preds = engine.predict_image(img_path)
            lat = time.time() - t0
            latencies.append(lat)

            img_ann, n = draw_detections(img, preds, conf_thresh=args.conf)
            records = preds_to_records(preds, image_id=idx, conf_thresh=args.conf)
            all_records.extend(records)
            confidences.extend([r["confidence"] for r in records])
            all_stats["total_detections"] += n
            all_stats["total_images"] += 1

            out_img_path = os.path.join(annotated_dir, os.path.basename(img_path))
            cv2.imwrite(out_img_path, img_ann)

            if idx % 10 == 0:
                log(f"  Image {idx+1}/{len(image_paths)} | detections={n} | lat={lat:.3f}s")

        # Save preview
        if image_paths:
            preview_path = os.path.join(run_dir, "preview.jpg")
            first = cv2.imread(image_paths[0])
            if first is not None:
                preds0 = engine.predict_image(image_paths[0])
                first, _ = draw_detections(first, preds0, conf_thresh=args.conf)
                cv2.imwrite(preview_path, first)

    else:
        log(f"[ERROR] Source not found: {source}")
        sys.exit(1)

    # ── Compute summary stats ─────────────────────────────────────────────────
    total_lat = sum(latencies) if latencies else 1e-9
    avg_lat   = total_lat / max(len(latencies), 1)
    fps_out   = 1.0 / avg_lat if avg_lat > 0 else 0
    avg_conf  = sum(r["confidence"] for r in all_records) / max(len(all_records), 1)

    all_stats["avg_latency_s"] = round(avg_lat, 4)
    all_stats["fps"]           = round(fps_out, 2)
    all_stats["avg_confidence"] = round(avg_conf, 4)
    all_stats["mode"]          = args.mode
    all_stats["confidence_threshold"] = args.conf
    all_stats["sahi_enabled"]  = cfg["use_sahi"]
    all_stats["merge_strategy"] = cfg["merge_strategy"]
    all_stats["checkpoint"]    = args.weights
    all_stats["config"]        = config_path
    all_stats["run_dir"]       = run_dir

    # ── Save outputs ──────────────────────────────────────────────────────────
    # detections.json
    det_json = os.path.join(run_dir, "detections.json")
    with open(det_json, "w", encoding="utf-8") as f:
        json.dump(all_records, f, indent=2)

    # detections.csv
    det_csv = os.path.join(run_dir, "detections.csv")
    if all_records:
        with open(det_csv, "w", newline="", encoding="utf-8") as f:
            writer_csv = csv.DictWriter(f, fieldnames=all_records[0].keys())
            writer_csv.writeheader()
            writer_csv.writerows(all_records)

    # statistics.json
    stats_json = os.path.join(run_dir, "statistics.json")
    with open(stats_json, "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2)

    # runtime.txt
    runtime_path = os.path.join(run_dir, "runtime.txt")
    with open(runtime_path, "w", encoding="utf-8") as f:
        f.write(f"Total items processed : {all_stats['total_images']}\n")
        f.write(f"Total detections      : {all_stats['total_detections']}\n")
        f.write(f"Average latency       : {avg_lat:.4f}s\n")
        f.write(f"FPS                   : {fps_out:.2f}\n")
        f.write(f"Avg confidence        : {avg_conf:.4f}\n")
        f.write(f"Engine load time      : {load_time:.1f}s\n")

    # summary.md
    summary_path = os.path.join(run_dir, "summary.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"# Production Run Summary\n\n")
        f.write(f"**Run directory:** `{run_dir}`\n\n")
        f.write(f"## Configuration\n")
        f.write(f"- Mode: `{args.mode}`\n")
        f.write(f"- Checkpoint: `{args.weights}`\n")
        f.write(f"- Config: `{config_path}`\n")
        f.write(f"- Confidence threshold: `{args.conf}`\n")
        f.write(f"- SAHI: `{cfg['use_sahi']}` (slice={args.slice}, overlap={args.overlap})\n")
        f.write(f"- Merge strategy: `{cfg['merge_strategy']}`\n\n")
        f.write(f"## Results\n")
        f.write(f"| Metric | Value |\n|--------|-------|\n")
        f.write(f"| Total items | {all_stats['total_images']} |\n")
        f.write(f"| Total detections | {all_stats['total_detections']} |\n")
        f.write(f"| Avg latency | {avg_lat:.3f}s |\n")
        f.write(f"| FPS | {fps_out:.2f} |\n")
        f.write(f"| Avg confidence | {avg_conf:.3f} |\n\n")
        f.write(f"## Output Files\n")
        f.write(f"- `detections.json` — all raw detections\n")
        f.write(f"- `detections.csv` — CSV-formatted detections\n")
        f.write(f"- `statistics.json` — runtime stats\n")
        f.write(f"- `runtime.txt` — human-readable runtime\n")
        f.write(f"- `execution_log.txt` — full execution log\n")

    log(f"=== Run Complete ===")
    log(f"Total items   : {all_stats['total_images']}")
    log(f"Total dets    : {all_stats['total_detections']}")
    log(f"Avg latency   : {avg_lat:.3f}s")
    log(f"FPS           : {fps_out:.2f}")
    log(f"Avg confidence: {avg_conf:.3f}")
    log(f"Outputs saved to: {run_dir}")


if __name__ == "__main__":
    main()

"""
Real-World Validation Script
Runs the production detector on provided images/videos.
Usage:
    python -u scripts/run_real_world_validation.py --source <path>
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

LOG_FILE = os.path.join(ROOT, "REAL_WORLD_VALIDATION.md")

PYTHON = r"C:\Users\srika\AppData\Local\Programs\Python\Python311\python.exe"
CHECKPOINT = os.path.join(ROOT, "work_dirs", "master_dataset_baseline", "best_coco_bbox_mAP_epoch_12.pth")
CONFIG = os.path.join(ROOT, "work_dirs", "master_dataset_baseline", "master_dataset_baseline.py")

LABEL_COLOR = (0, 200, 50)
LABEL_TXT   = "Aerial Object"
CONF_THRESH = 0.15


def draw_detections(img, preds, conf=0.15):
    n = 0
    for p in preds:
        score = p.score.value
        if score < conf:
            continue
        x1 = int(p.bbox.minx); y1 = int(p.bbox.miny)
        x2 = int(p.bbox.maxx); y2 = int(p.bbox.maxy)
        cv2.rectangle(img, (x1, y1), (x2, y2), LABEL_COLOR, 2)
        label = f"{LABEL_TXT} {score*100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (x1, y1-th-6), (x1+tw+4, y1), LABEL_COLOR, -1)
        cv2.putText(img, label, (x1+2, y1-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        n += 1
    return img, n


def run_on_source(source, engine, out_dir, label):
    os.makedirs(out_dir, exist_ok=True)
    records = []

    is_video = source.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))
    if is_video:
        cap = cv2.VideoCapture(source)
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        out_vid = os.path.join(out_dir, f"annotated_{label}.mp4")
        writer = cv2.VideoWriter(out_vid, cv2.VideoWriter_fourcc(*'mp4v'), fps_in, (w, h))

        idx = 0
        latencies = []
        from PIL import Image as PILImage
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            pil = PILImage.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            t0 = time.time()
            preds = engine._predict_standard(pil)
            latencies.append(time.time() - t0)
            frame, n = draw_detections(frame, preds, CONF_THRESH)
            for p in preds:
                if p.score.value >= CONF_THRESH:
                    records.append({
                        "frame": idx, "x1": float(p.bbox.minx), "y1": float(p.bbox.miny),
                        "x2": float(p.bbox.maxx), "y2": float(p.bbox.maxy),
                        "confidence": float(p.score.value), "label": LABEL_TXT
                    })
            writer.write(frame)
            idx += 1
            if idx % 100 == 0:
                print(f"  Frame {idx}/{total}...", flush=True)

        cap.release()
        writer.release()
        print(f"  Video saved: {out_vid}")
        avg_lat = sum(latencies) / max(len(latencies), 1)
        fps = 1.0 / avg_lat if avg_lat > 0 else 0
        summary = {
            "source": source, "type": "video", "frames": idx,
            "total_detections": len(records), "avg_latency_s": avg_lat, "fps": fps
        }
    else:
        img = cv2.imread(source)
        if img is None:
            print(f"ERROR: Cannot read {source}")
            return None, []
        t0 = time.time()
        preds = engine.predict_image(source)
        lat = time.time() - t0
        img, n = draw_detections(img, preds, CONF_THRESH)
        out_img = os.path.join(out_dir, f"annotated_{label}_{os.path.basename(source)}")
        cv2.imwrite(out_img, img)
        print(f"  Image saved: {out_img}")
        for p in preds:
            if p.score.value >= CONF_THRESH:
                records.append({
                    "image": source, "x1": float(p.bbox.minx), "y1": float(p.bbox.miny),
                    "x2": float(p.bbox.maxx), "y2": float(p.bbox.maxy),
                    "confidence": float(p.score.value), "label": LABEL_TXT
                })
        summary = {
            "source": source, "type": "image",
            "total_detections": n, "avg_latency_s": lat, "fps": 1/lat if lat > 0 else 0
        }

    det_json = os.path.join(out_dir, f"detections_{label}.json")
    with open(det_json, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    return summary, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", nargs="+", required=True, help="Image or video paths")
    parser.add_argument("--out", default=os.path.join(ROOT, "outputs", "real_world_validation"))
    args = parser.parse_args()

    from inference.inference_engine import AdvancedInferenceEngine

    cfg = {
        "model_config": CONFIG,
        "checkpoint": CHECKPOINT,
        "confidence_threshold": CONF_THRESH,
        "slice_size": 512,
        "overlap_ratio": 0.25,
        "nms_iou_threshold": 0.5,
        "use_sahi": True,
        "merge_strategy": "soft-nms-gaussian",
        "use_tta": False,
        "use_auto_zoom": False,
    }

    print("Loading production engine (SAHI + Soft-NMS)...", flush=True)
    t0 = time.time()
    engine = AdvancedInferenceEngine(cfg)
    print(f"Engine ready in {time.time()-t0:.1f}s", flush=True)

    all_summaries = []
    for i, src in enumerate(args.source):
        label = f"source_{i+1}"
        print(f"\nProcessing: {src}", flush=True)
        summary, _ = run_on_source(src, engine, args.out, label)
        if summary:
            all_summaries.append(summary)

    # Write REAL_WORLD_VALIDATION.md
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write(f"# Real-World Validation Report\n\n")
        f.write(f"**Date:** {ts}\n")
        f.write(f"**Pipeline:** Baseline + SAHI (512x512, overlap=0.25) + Soft-NMS\n")
        f.write(f"**Checkpoint:** `best_coco_bbox_mAP_epoch_12.pth`\n")
        f.write(f"**Confidence Threshold:** {CONF_THRESH}\n\n")
        f.write(f"## Sources Processed\n\n")
        f.write(f"| Source | Type | Frames/Images | Detections | FPS |\n")
        f.write(f"|--------|------|--------------|------------|-----|\n")
        for s in all_summaries:
            n = s.get("frames", 1)
            f.write(f"| `{os.path.basename(s['source'])}` | {s['type']} | {n} | {s['total_detections']} | {s['fps']:.2f} |\n")
        f.write(f"\n## Notes\n")
        f.write(f"- All detections unified as **Aerial Object**\n")
        f.write(f"- Annotated outputs saved to `{args.out}/`\n")
        f.write(f"- Detection JSON files saved per source\n")

    print(f"\nREAL_WORLD_VALIDATION.md written.", flush=True)


if __name__ == "__main__":
    main()

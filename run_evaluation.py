import os
import cv2
import json
import csv
import time
import psutil
import torch
import numpy as np

from detection.model import DetectionModel
from tracking.tracker import ObjectTracker
from sr.model import SuperResolutionModel
from stabilization.factory import build_stabilizer
from stabilization.export_log import StabilizationLogWriter

import sys

# ==========================================
# Config
# ==========================================
VIDEO_PATH = sys.argv[1] if len(sys.argv) > 1 else "The_drone_should_not_be_this_m (1).mp4"
OUTPUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "reports"
OUTPUT_VIDEO = os.path.join(OUTPUT_DIR, "output_annotated.mp4")

# Analytics Data Structures
detection_log = []
tracking_log = []
performance_log = []

class Analytics:
    def __init__(self):
        self.class_counts = {}
        self.confidences = []
        self.track_lifecycles = {}  # id -> {start, end, missed_frames}
        self.id_switches = 0
        self.total_frames = 0
        self.start_time = time.time()
        
    def log_detection(self, frame_idx, bbox, label, score):
        self.class_counts[label] = self.class_counts.get(label, 0) + 1
        self.confidences.append(score)
        
        detection_log.append({
            "frame": frame_idx,
            "label": label,
            "confidence": score,
            "bbox": list(bbox)
        })
        
    def log_track(self, frame_idx, track_id, label, score, bbox):
        if track_id not in self.track_lifecycles:
            self.track_lifecycles[track_id] = {"start": frame_idx, "end": frame_idx, "missed": 0, "last_seen": frame_idx}
        else:
            diff = frame_idx - self.track_lifecycles[track_id]["last_seen"]
            if diff > 1:
                self.track_lifecycles[track_id]["missed"] += (diff - 1)
            self.track_lifecycles[track_id]["end"] = frame_idx
            self.track_lifecycles[track_id]["last_seen"] = frame_idx
            
        tracking_log.append({
            "frame": frame_idx,
            "track_id": track_id,
            "label": label,
            "bbox": list(bbox)
        })
        
    def get_summary(self):
        return {
            "total_detections": len(self.confidences),
            "class_counts": self.class_counts,
            "confidence_avg": float(np.mean(self.confidences)) if self.confidences else 0.0,
            "confidence_min": float(np.min(self.confidences)) if self.confidences else 0.0,
            "confidence_max": float(np.max(self.confidences)) if self.confidences else 0.0,
            "total_tracks": len(self.track_lifecycles),
            "longest_track_frames": max([t["end"] - t["start"] for t in self.track_lifecycles.values()]) if self.track_lifecycles else 0
        }

def draw_hud(frame, metrics):
    y = 20
    for k, v in metrics.items():
        text = f"{k}: {v}"
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        y += 25

STAB_CONFIG = "stabilization/temporal_stabilization.yaml"

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("[1/5] Initializing Models...")
    try:
        sr_model = SuperResolutionModel(scale=4)
        print("SR Model initialized.")
    except Exception as e:
        print(f"Error initializing SR: {e}")
        return
        
    try:
        detector = DetectionModel(
            config_path="configs/custom_faster_rcnn_swin.py",
            checkpoint_path="production/epoch_12_hybrid_v1_best.pth",
            device='cuda:0' if torch.cuda.is_available() else 'cpu'
        )
        print("Detector initialized.")
    except Exception as e:
        print(f"Error initializing Detector: {e}")
        return
        
    try:
        tracker = ObjectTracker(min_frames=3)
        print("Tracker initialized.")
    except Exception as e:
        print(f"Error initializing Tracker: {e}")
        return

    # ── Temporal Stabilizer ─────────────────────────────────────
    try:
        stabilizer = build_stabilizer(STAB_CONFIG)
        print(f"Stabilizer initialized: {stabilizer}")
    except Exception as e:
        print(f"Warning: Stabilizer init failed ({e}). Continuing without stabilization.")
        from stabilization.no_smoothing import NoSmoothing
        from stabilization.context import TemporalStabilizer
        stabilizer = TemporalStabilizer(NoSmoothing(), enabled=False)

    stab_log_path = os.path.join(OUTPUT_DIR, "stabilization_log.csv")
    stab_log = StabilizationLogWriter(stab_log_path)
    stab_log.open()

    print("[2/5] Opening Video...")
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Failed to open {VIDEO_PATH}")
        return
        
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # SR scales resolution by 4
    out_w, out_h = src_w * 4, src_h * 4
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, src_fps, (out_w, out_h))
    
    analytics = Analytics()
    analytics.total_frames = total_frames
    
    print(f"[3/5] Processing {total_frames} frames (SR Enabled)...")
    frame_idx = 0
    
    process = psutil.Process(os.getpid())
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        t_start = time.perf_counter()
        
        # 1. SR
        t_sr_s = time.perf_counter()
        sr_frame = sr_model.enhance(frame)
        t_sr = time.perf_counter() - t_sr_s
        
        # 2. Detect
        t_det_s = time.perf_counter()
        detections = detector.predict(sr_frame)
        t_det = time.perf_counter() - t_det_s
        
        # Log detections
        for det in detections:
            analytics.log_detection(frame_idx, det["bbox"], det["label"], det["score"])
            
        # 3. Track
        t_trk_s = time.perf_counter()
        raw_tracks = tracker.update(detections, sr_frame)
        t_trk = time.perf_counter() - t_trk_s

        # 3b. Temporal Stabilization
        t_stab_s = time.perf_counter()
        tracks = stabilizer.update(raw_tracks, frame_idx)
        t_stab = time.perf_counter() - t_stab_s

        # Export stabilization log
        stab_log.write_frame(frame_idx, tracks, latency_us=t_stab * 1e6)

        # Log tracks (use stabilized bbox for analytics)
        for t in tracks:
            analytics.log_track(frame_idx, t["track_id"], t.get("label", "Object"), t.get("score", 0.0), t["bbox"])
        
        t_total = time.perf_counter() - t_start
        fps = 1.0 / t_total if t_total > 0 else 0
        
        # VRAM
        vram = torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0
        ram = process.memory_info().rss / (1024**3)
        
        performance_log.append({
            "frame": frame_idx,
            "fps": fps,
            "sr_latency": t_sr,
            "det_latency": t_det,
            "trk_latency": t_trk,
            "ram_gb": ram,
            "vram_gb": vram
        })
        
        # 4. Render
        for t in tracks:
            x1, y1, x2, y2 = map(int, t["bbox"])
            tid = t["track_id"]
            lbl = t.get("label", "Object")
            conf = t.get("score", 0.0)
            
            # Make the box broader and clearer (thickness 6)
            cv2.rectangle(sr_frame, (x1, y1), (x2, y2), (0, 255, 0), 6)
            
            text = f"{lbl} {tid} {conf:.2f}"
            
            # Draw text background
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.5
            thickness = 3
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            
            text_x = x1
            text_y = max(text_height + 10, y1 - 15)
            
            # Draw filled black rectangle for text background
            cv2.rectangle(sr_frame, (text_x, text_y - text_height - 5), (text_x + text_width, text_y + baseline - 5), (0, 0, 0), -1)
            
            # Draw white text over black background
            cv2.putText(sr_frame, text, (text_x, text_y - 5), font, font_scale, (255, 255, 255), thickness)
            
        draw_hud(sr_frame, {
            "Frame": f"{frame_idx}/{total_frames}",
            "FPS": f"{fps:.1f}",
            "SR(ms)": f"{t_sr*1000:.1f}",
            "Det(ms)": f"{t_det*1000:.1f}",
            "Trk(ms)": f"{t_trk*1000:.1f}",
            "Stab(ms)": f"{t_stab*1000:.2f}",
            "Strat": stabilizer.strategy_name[:6],
            "Tracks": len(tracks),
            "VRAM(GB)": f"{vram:.2f}"
        })
        
        writer.write(sr_frame)
        frame_idx += 1
        
        if frame_idx % 10 == 0:
            print(f"Processed {frame_idx}/{total_frames} | FPS: {fps:.1f} | VRAM: {vram:.1f}GB")
            
    cap.release()
    writer.release()
    stab_log.close()

    # Save stabilizer benchmark
    stab_bench = stabilizer.get_benchmark()
    with open(os.path.join(OUTPUT_DIR, "stabilization_benchmark.json"), "w") as f:
        import json as _json
        _json.dump(stab_bench, f, indent=4)
    print(f"[Stabilizer] Benchmark: avg={stab_bench['avg_latency_us']:.1f}µs | "
          f"ghosts={stab_bench['ghost_frames']} | resets={stab_bench['resets']}")
    
    print("[4/5] Saving Reports...")
    
    # Save CSVs
    with open(os.path.join(OUTPUT_DIR, "detection_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "label", "confidence", "bbox"])
        w.writeheader()
        w.writerows(detection_log)
        
    with open(os.path.join(OUTPUT_DIR, "tracking_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "track_id", "label", "bbox"])
        w.writeheader()
        w.writerows(tracking_log)
        
    # Save JSONs
    with open(os.path.join(OUTPUT_DIR, "detection_report.json"), "w") as f:
        json.dump(analytics.get_summary(), f, indent=4)
        
    with open(os.path.join(OUTPUT_DIR, "tracking_report.json"), "w") as f:
        json.dump(analytics.track_lifecycles, f, indent=4)
        
    with open(os.path.join(OUTPUT_DIR, "performance_report.json"), "w") as f:
        json.dump(performance_log, f, indent=4)
        
    total_time = time.time() - analytics.start_time
    print(f"[5/5] Complete! Total runtime: {total_time:.1f}s")
    
if __name__ == "__main__":
    main()

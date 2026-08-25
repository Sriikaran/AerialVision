"""
generate_comparison.py — Generate all comparison and debug videos.

Uses existing CSV logs (tracking_log.csv, detection_log.csv) from previous runs
to re-render frames with each stabilization strategy applied.

This avoids re-running the expensive ESRGAN pipeline.

Output videos (all saved to reports/comparisons/):
  comparison_no_smoothing.mp4
  comparison_ema.mp4
  comparison_kalman_ema.mp4
  comparison_one_euro.mp4
  split_screen.mp4        — 3-way split (raw | EMA | KalmanEMA)
  side_by_side.mp4        — 2-way (NoSmoothing vs KalmanEMA)
  debug_diagnostic.mp4    — raw=red, smoothed=green, kalman=blue, trail, velocity arrow
"""

import os
import sys
import csv
import math
import yaml
import cv2
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stabilization.factory import build_stabilizer_by_name, AVAILABLE_STRATEGIES
from stabilization.metrics import SmoothnessMetrics

# ============================================================
# Config
# ============================================================
VIDEO_PATH    = sys.argv[1] if len(sys.argv) > 1 else "Generate_a_highly_realistic_c.mp4"
TRACKING_LOG  = sys.argv[2] if len(sys.argv) > 2 else "reports2/tracking_log.csv"
DETECTION_LOG = sys.argv[3] if len(sys.argv) > 3 else "reports2/detection_log.csv"
OUT_DIR       = sys.argv[4] if len(sys.argv) > 4 else "reports2/comparisons"
YAML_PATH     = "stabilization/temporal_stabilization.yaml"

os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# Load YAML config
# ============================================================
with open(YAML_PATH) as f:
    BASE_CONFIG = yaml.safe_load(f)

# ============================================================
# Load CSV logs
# ============================================================

def load_tracking_log(path):
    tracks_by_frame = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            f_idx = int(row["frame"])
            tracks_by_frame[f_idx].append({
                "track_id": int(row["track_id"]),
                "bbox":     eval(row["bbox"]),
                "label":    row["label"],
                "class_id": 0,
                "age":      10,
                "score":    0.75,  # placeholder; will be overridden by detection match
            })
    return tracks_by_frame

def load_detection_log(path):
    dets_by_frame = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            f_idx = int(row["frame"])
            dets_by_frame[f_idx].append({
                "bbox":       eval(row["bbox"]),
                "confidence": float(row["confidence"]),
            })
    return dets_by_frame

def match_confidence(track_bbox, dets):
    """Match best detection confidence to a tracking bbox via IoU."""
    best_iou = 0.0
    best_conf = 0.75
    for d in dets:
        b = d["bbox"]
        t = track_bbox
        ix1 = max(t[0], b[0]); iy1 = max(t[1], b[1])
        ix2 = min(t[2], b[2]); iy2 = min(t[3], b[3])
        iw = max(0, ix2-ix1); ih = max(0, iy2-iy1)
        inter = iw * ih
        ua = (t[2]-t[0])*(t[3]-t[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
        iou = inter / ua if ua > 0 else 0.0
        if iou > best_iou:
            best_iou = iou
            best_conf = d["confidence"]
    return best_conf

# ============================================================
# Draw helpers
# ============================================================

BOX_COLORS = {
    "no_smoothing": (0, 100, 255),   # orange
    "ema":          (0, 200, 255),   # yellow
    "kalman_ema":   (0, 255, 0),     # green
    "one_euro":     (255, 180, 0),   # cyan
    "raw":          (0, 0, 255),     # red
    "kalman_pred":  (255, 100, 0),   # blue
}

def draw_box(frame, bbox, color, thickness=4, label=None, conf=None):
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    if label is not None:
        text = f"{label} {conf:.2f}" if conf is not None else label
        font = cv2.FONT_HERSHEY_SIMPLEX
        fs = 1.2; th = 2
        (tw, tht), bl = cv2.getTextSize(text, font, fs, th)
        ty = max(tht + 8, y1 - 10)
        cv2.rectangle(frame, (x1, ty - tht - 4), (x1 + tw, ty + bl - 4), (0,0,0), -1)
        cv2.putText(frame, text, (x1, ty - 4), font, fs, (255,255,255), th)

def draw_velocity_arrow(frame, cx, cy, vx, vy, color=(255, 255, 0)):
    scale = 5.0
    ex = int(cx + vx * scale)
    ey = int(cy + vy * scale)
    cv2.arrowedLine(frame, (int(cx), int(cy)), (ex, ey), color, 2, tipLength=0.3)

def draw_trail(frame, history, color=(255, 255, 0)):
    """Draw center trail from history list of (cx, cy)."""
    for i in range(1, len(history)):
        alpha = i / len(history)
        c = tuple(int(alpha * v) for v in color)
        cv2.circle(frame, (int(history[i][0]), int(history[i][1])), 3, c, -1)

def add_label_bar(frame, text, color=(50, 50, 50)):
    """Add a colored label bar at the bottom of a frame."""
    h, w = frame.shape[:2]
    bar = np.ones((40, w, 3), dtype=np.uint8) * np.array(color, dtype=np.uint8)
    cv2.putText(bar, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
    return np.vstack([frame, bar])

# ============================================================
# Render single strategy
# ============================================================

def render_strategy(strategy_name, tracks_by_frame, dets_by_frame,
                    video_path, out_path, debug=False):
    """Render one comparison video for a given strategy."""
    stabilizer = build_stabilizer_by_name(strategy_name, BASE_CONFIG)
    metrics    = SmoothnessMetrics(strategy_name)

    cap  = cv2.VideoCapture(video_path)
    fps  = cap.get(cv2.CAP_PROP_FPS)
    sw   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    sh   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ow, oh = sw * 4, sh * 4  # match SR-upscaled resolution

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_path, fourcc, fps, (ow, oh + 40))

    trail_history = defaultdict(list)  # track_id -> [(cx, cy), ...]
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_CUBIC)

        raw_tracks = tracks_by_frame.get(frame_idx, [])
        dets       = dets_by_frame.get(frame_idx, [])

        # Inject matched confidence
        for t in raw_tracks:
            t["score"] = match_confidence(t["bbox"], dets)
            t["raw_bbox"] = list(t["bbox"])
            t["raw_score"] = t["score"]

        stable_tracks = stabilizer.update(raw_tracks, frame_idx)

        for t in stable_tracks:
            metrics.update(t)
            color = BOX_COLORS.get(strategy_name, (0, 255, 0))
            x1,y1,x2,y2 = t["bbox"]
            cx, cy = (x1+x2)/2, (y1+y2)/2

            if debug:
                # Debug: raw (red), smoothed (green), kalman pred (blue)
                draw_box(frame, t["raw_bbox"], BOX_COLORS["raw"], thickness=2)
                draw_box(frame, t["bbox"],     BOX_COLORS["kalman_ema"], thickness=4,
                         label=t.get("label",""), conf=t.get("score",0))
                if t.get("kalman_prediction"):
                    draw_box(frame, t["kalman_prediction"], BOX_COLORS["kalman_pred"],
                             thickness=2)
                # Velocity arrow
                vx, vy = t.get("velocity", [0, 0])
                draw_velocity_arrow(frame, cx, cy, vx, vy)
                # Trail
                hist = trail_history[t["track_id"]]
                hist.append((cx, cy))
                if len(hist) > 30: hist.pop(0)
                draw_trail(frame, hist)
            else:
                # Normal: draw stabilized box
                lbl = "(ghost)" if t.get("is_ghost") else t.get("label","")
                draw_box(frame, t["bbox"], color, thickness=5,
                         label=lbl, conf=t.get("score", 0.0))

        label_text = f"Strategy: {strategy_name.upper()}  |  Frame: {frame_idx}"
        if debug:
            label_text = "DEBUG  |  Red=Raw  Green=Stabilized  Blue=Kalman  Yellow=Velocity"
        labelled = add_label_bar(frame, label_text)
        writer.write(labelled)
        frame_idx += 1

    cap.release()
    writer.release()
    summary = metrics.summary()
    print(f"  [{strategy_name:15s}] -> {out_path}")
    print(f"   disp={summary.get('center_displacement_mean',0):.1f}px | "
          f"jerk={summary.get('jerk_mean',0):.2f} | "
          f"conf_var={summary.get('conf_variance',0):.4f}")
    return summary


# ============================================================
# Split-screen composition
# ============================================================

def make_split_screen(video_paths, out_path, n_cols=3):
    """Horizontally concatenate multiple videos frame by frame."""
    caps = [cv2.VideoCapture(p) for p in video_paths]
    fps  = caps[0].get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = None

    while True:
        frames = []
        ok = True
        for cap in caps:
            ret, f = cap.read()
            if not ret:
                ok = False; break
            frames.append(f)
        if not ok or len(frames) < len(caps):
            break

        # Resize all to same height
        target_h = frames[0].shape[0]
        resized = []
        for f in frames:
            if f.shape[0] != target_h:
                scale = target_h / f.shape[0]
                f = cv2.resize(f, (int(f.shape[1]*scale), target_h))
            resized.append(f)

        combined = np.hstack(resized)
        if writer is None:
            h, w = combined.shape[:2]
            writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
        writer.write(combined)

    for cap in caps: cap.release()
    if writer: writer.release()
    print(f"  [split_screen]    -> {out_path}")


# ============================================================
# Main
# ============================================================

def main():
    print(f"Loading logs from: {TRACKING_LOG}, {DETECTION_LOG}")
    tracks_by_frame = load_tracking_log(TRACKING_LOG)
    dets_by_frame   = load_detection_log(DETECTION_LOG)
    total_frames    = max(tracks_by_frame.keys()) + 1 if tracks_by_frame else 0
    print(f"Loaded {total_frames} frames, {sum(len(v) for v in tracks_by_frame.values())} track entries")

    print("\n=== Rendering individual strategy comparisons ===")
    strategy_videos = {}
    all_summaries   = {}

    for strat in AVAILABLE_STRATEGIES:
        out_file = os.path.join(OUT_DIR, f"comparison_{strat}.mp4")
        summary = render_strategy(
            strat, tracks_by_frame, dets_by_frame,
            VIDEO_PATH, out_file, debug=False
        )
        strategy_videos[strat] = out_file
        all_summaries[strat]   = summary

    print("\n=== Rendering debug diagnostic video ===")
    debug_out = os.path.join(OUT_DIR, "debug_diagnostic.mp4")
    render_strategy(
        "kalman_ema", tracks_by_frame, dets_by_frame,
        VIDEO_PATH, debug_out, debug=True
    )

    print("\n=== Compositing split-screen videos ===")
    # 3-way: no_smoothing | ema | kalman_ema
    split3_paths = [strategy_videos["no_smoothing"],
                    strategy_videos["ema"],
                    strategy_videos["kalman_ema"]]
    make_split_screen(split3_paths, os.path.join(OUT_DIR, "split_screen.mp4"), n_cols=3)

    # 2-way: no_smoothing vs kalman_ema
    make_split_screen(
        [strategy_videos["no_smoothing"], strategy_videos["kalman_ema"]],
        os.path.join(OUT_DIR, "side_by_side.mp4"), n_cols=2
    )

    # Print ablation summary table
    print("\n=== Ablation Summary ===")
    print(f"{'Strategy':<18} {'Displacement':>14} {'Jerk':>10} {'AreaVar':>12} {'ConfVar':>12} {'GhostRatio':>12}")
    print("-" * 82)
    for strat, s in all_summaries.items():
        print(f"{strat:<18} "
              f"{s.get('center_displacement_mean',0):>14.2f} "
              f"{s.get('jerk_mean',0):>10.4f} "
              f"{s.get('area_variance',0):>12.1f} "
              f"{s.get('conf_variance',0):>12.5f} "
              f"{s.get('ghost_ratio',0):>12.4f}")

    import json
    with open(os.path.join(OUT_DIR, "ablation_metrics.json"), "w") as f:
        json.dump(all_summaries, f, indent=4)

    print(f"\nAll outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()

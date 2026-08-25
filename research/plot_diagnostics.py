import os
import sys
import yaml
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stabilization.factory import build_stabilizer_by_name, AVAILABLE_STRATEGIES
from stabilization.generate_comparison import load_tracking_log, load_detection_log, match_confidence

YAML_PATH = "stabilization/temporal_stabilization.yaml"
TRACKING = "reports/tracking_log.csv"
DETECTION = "reports/detection_log.csv"
OUT_DIR = "research/plots"

def plot_diagnostics():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(YAML_PATH, encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    tracks_by_frame = load_tracking_log(TRACKING)
    dets_by_frame = load_detection_log(DETECTION)
    max_frame = max(tracks_by_frame.keys()) if tracks_by_frame else 0
    
    # Run all strategies and collect data
    data = {strat: {"x": [], "y": [], "area": [], "aspect": []} for strat in AVAILABLE_STRATEGIES}
    
    for strat in AVAILABLE_STRATEGIES:
        stabilizer = build_stabilizer_by_name(strat, config)
        for f_idx in range(max_frame + 1):
            raw_tracks = tracks_by_frame.get(f_idx, [])
            dets = dets_by_frame.get(f_idx, [])
            for t in raw_tracks:
                t["score"] = match_confidence(t["bbox"], dets)
                t["raw_bbox"] = list(t["bbox"])
                t["raw_score"] = t["score"]
                
            stable_tracks = stabilizer.update(raw_tracks, f_idx)
            
            # Just take the first track for plotting
            if stable_tracks:
                t = stable_tracks[0]
                box = t["bbox"]
                cx, cy = (box[0] + box[2])/2, (box[1] + box[3])/2
                w, h = box[2] - box[0], box[3] - box[1]
                data[strat]["x"].append(cx)
                data[strat]["y"].append(cy)
                data[strat]["area"].append(w * h)
                data[strat]["aspect"].append(w / h if h > 0 else 1)
            else:
                for k in data[strat]:
                    data[strat][k].append(np.nan)

    frames = np.arange(max_frame + 1)
    
    # Plot 1: Trajectory (X vs Y)
    plt.figure(figsize=(10, 8))
    for strat in AVAILABLE_STRATEGIES:
        plt.plot(data[strat]["x"], data[strat]["y"], label=strat, alpha=0.7)
    plt.title("Trajectory (X vs Y)")
    plt.legend()
    plt.savefig(f"{OUT_DIR}/trajectory.png")
    plt.close()
    
    # Plot 2: Bounding Box Area over Time
    plt.figure(figsize=(12, 5))
    for strat in AVAILABLE_STRATEGIES:
        plt.plot(frames, data[strat]["area"], label=strat, alpha=0.7)
    plt.title("Bounding Box Area over Time (Breathing Effect)")
    plt.xlabel("Frame")
    plt.ylabel("Area (px^2)")
    plt.legend()
    plt.savefig(f"{OUT_DIR}/bbox_area.png")
    plt.close()

    # Plot 3: X-coordinate over Time (Smoothness)
    plt.figure(figsize=(12, 5))
    for strat in AVAILABLE_STRATEGIES:
        plt.plot(frames, data[strat]["x"], label=strat, alpha=0.7)
    plt.title("X-Coordinate over Time")
    plt.xlabel("Frame")
    plt.ylabel("X Position")
    plt.xlim(100, 200) # Zoom in to see jitter
    plt.legend()
    plt.savefig(f"{OUT_DIR}/x_position_zoom.png")
    plt.close()

    print(f"Generated diagnostic plots in {OUT_DIR}/")

if __name__ == "__main__":
    plot_diagnostics()

"""
kalman_investigation.py — Deep dive into KalmanEMA state variables during fast_flight.
"""

import os
import sys
import yaml
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stabilization.factory import build_stabilizer_by_name
from stabilization.generate_comparison import load_tracking_log, load_detection_log, match_confidence

YAML_PATH = "stabilization/temporal_stabilization.yaml"
TRACKING = "reports2/tracking_log.csv"
DETECTION = "reports2/detection_log.csv"

def investigate():
    with open(YAML_PATH, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Use constant velocity to replicate the initial ablation results
    config["KALMAN_MOTION_MODEL"] = "constant_velocity"
    
    tracks_by_frame = load_tracking_log(TRACKING)
    dets_by_frame = load_detection_log(DETECTION)
    
    stabilizer = build_stabilizer_by_name("kalman_ema", config)
    
    max_frame = max(tracks_by_frame.keys()) if tracks_by_frame else 0
    
    innovations = []
    prediction_errors = []
    velocities = []
    resets = 0
    
    for f_idx in range(max_frame + 1):
        raw_tracks = tracks_by_frame.get(f_idx, [])
        dets = dets_by_frame.get(f_idx, [])
        for t in raw_tracks:
            t["score"] = match_confidence(t["bbox"], dets)
            t["raw_bbox"] = list(t["bbox"])
            t["raw_score"] = t["score"]
            
        stable_tracks = stabilizer.update(raw_tracks, f_idx)
        
        for t in stable_tracks:
            if "innovation" in t:
                innov = np.linalg.norm(t["innovation"])
                innovations.append(innov)
            
            if "velocity" in t:
                vel = np.linalg.norm(t["velocity"])
                velocities.append(vel)
                
            if t.get("kalman_prediction") and "raw_bbox" in t:
                pred = t["kalman_prediction"]
                raw = t["raw_bbox"]
                pred_cx = (pred[0] + pred[2]) / 2.0
                pred_cy = (pred[1] + pred[3]) / 2.0
                raw_cx = (raw[0] + raw[2]) / 2.0
                raw_cy = (raw[1] + raw[3]) / 2.0
                err = np.sqrt((pred_cx - raw_cx)**2 + (pred_cy - raw_cy)**2)
                prediction_errors.append(err)

    bench = stabilizer.get_benchmark()
    resets = bench["resets"]
    
    print("=== KalmanEMA Investigation (fast_flight, constant_velocity) ===")
    print(f"Total tracking frames processed: {len(innovations)}")
    print(f"Mean Innovation: {np.mean(innovations):.2f} px")
    print(f"Max Innovation: {np.max(innovations):.2f} px")
    print(f"Mean Prediction Error: {np.mean(prediction_errors):.2f} px")
    print(f"Max Prediction Error: {np.max(prediction_errors):.2f} px")
    print(f"Mean Estimated Velocity: {np.mean(velocities):.2f} px/frame")
    print(f"State Resets triggered: {resets}")
    print("\nConclusion: If Prediction Error is high and Innovation is high, the Constant Velocity model is failing to anticipate the object's acceleration.")

if __name__ == "__main__":
    investigate()

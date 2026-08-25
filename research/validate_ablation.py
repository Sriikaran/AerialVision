"""
validate_ablation.py — Independent validation of ablation results and statistical testing.

Re-computes metrics per-track without reusing cached logs, performs Wilcoxon signed-rank 
tests to determine statistical significance, and generates ablation_validation.csv and 
statistical_validation.md.
"""

import os
import sys
import csv
import json
import yaml
import numpy as np
from scipy import stats
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stabilization.factory import build_stabilizer_by_name, AVAILABLE_STRATEGIES
from stabilization.metrics import SmoothnessMetrics
from stabilization.generate_comparison import load_tracking_log, load_detection_log, match_confidence

SEQUENCES = [
    {"name": "drone_maneuver", "track": "reports/tracking_log.csv", "det": "reports/detection_log.csv"},
    {"name": "fast_flight", "track": "reports2/tracking_log.csv", "det": "reports2/detection_log.csv"}
]

YAML_PATH = "stabilization/temporal_stabilization.yaml"
CSV_OUT = "research/ablation_validation.csv"
MD_OUT = "research/statistical_validation.md"


def run_validation():
    os.makedirs(os.path.dirname(CSV_OUT), exist_ok=True)
    with open(YAML_PATH, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Dictionary to hold per-track metrics: seq -> strat -> track_id -> dict
    all_metrics = defaultdict(lambda: defaultdict(dict))
    
    for seq in SEQUENCES:
        print(f"Processing {seq['name']}...")
        tracks_by_frame = load_tracking_log(seq["track"])
        dets_by_frame = load_detection_log(seq["det"])
        
        for strat in AVAILABLE_STRATEGIES:
            stabilizer = build_stabilizer_by_name(strat, config)
            metrics = SmoothnessMetrics(strat)
            
            # Reconstruct sequence
            max_frame = max(tracks_by_frame.keys()) if tracks_by_frame else 0
            for f_idx in range(max_frame + 1):
                raw_tracks = tracks_by_frame.get(f_idx, [])
                dets = dets_by_frame.get(f_idx, [])
                for t in raw_tracks:
                    t["score"] = match_confidence(t["bbox"], dets)
                    t["raw_bbox"] = list(t["bbox"])
                    t["raw_score"] = t["score"]
                
                stable_tracks = stabilizer.update(raw_tracks, f_idx)
                for t in stable_tracks:
                    metrics.update(t)
            
            per_track = metrics.per_track_dicts()
            for p in per_track:
                all_metrics[seq["name"]][strat][p["track_id"]] = p

    # Write per-track CSV
    fieldnames = [
        "sequence", "strategy", "track_id", "n_frames",
        "center_displacement_mean", "center_displacement_std",
        "acceleration_mean", "jerk_mean", "smoothness_index", "lag_index",
        "area_variance", "aspect_variance", "conf_variance", "ghost_ratio"
    ]
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for seq_name, strats in all_metrics.items():
            for strat, tracks in strats.items():
                for tid, m in tracks.items():
                    row = {"sequence": seq_name, "strategy": strat, **m}
                    writer.writerow(row)
    print(f"Exported per-track metrics to {CSV_OUT}")

    # Statistical testing
    md_lines = [
        "# Statistical Validation of Stabilization Strategies",
        "",
        "This report uses non-parametric Wilcoxon signed-rank tests to determine whether the improvements in smoothness and lag are statistically significant across tracked objects.",
        ""
    ]
    
    baseline = "ema"
    comparisons = ["no_smoothing", "kalman_ema", "one_euro"]
    metrics_to_test = [
        ("center_displacement_mean", "Lower"),
        ("jerk_mean", "Lower"),
        ("smoothness_index", "Lower"),
        ("lag_index", "Lower")
    ]
    
    for seq_name, strats in all_metrics.items():
        md_lines.extend([f"## Sequence: {seq_name}", ""])
        baseline_tracks = strats[baseline]
        track_ids = list(baseline_tracks.keys())
        
        if not track_ids:
            continue
            
        for comp in comparisons:
            comp_tracks = strats[comp]
            common_tids = [tid for tid in track_ids if tid in comp_tracks]
            if len(common_tids) < 3:
                md_lines.append(f"Not enough common tracks to compare {baseline} vs {comp}\n")
                continue
                
            md_lines.extend([f"### {baseline.upper()} vs {comp.upper()}", ""])
            
            for m_key, direction in metrics_to_test:
                val_base = np.array([baseline_tracks[tid][m_key] for tid in common_tids])
                val_comp = np.array([comp_tracks[tid][m_key] for tid in common_tids])
                
                mean_base, std_base = np.mean(val_base), np.std(val_base)
                mean_comp, std_comp = np.mean(val_comp), np.std(val_comp)
                
                # Wilcoxon test
                try:
                    stat, p = stats.wilcoxon(val_base, val_comp)
                except ValueError:
                    p = 1.0 # zero difference
                
                sig = "✅ **Significant**" if p < 0.05 else "❌ Not Significant"
                diff = mean_base - mean_comp
                effect = "Better" if (diff < 0 and direction == "Lower") or (diff > 0 and direction == "Higher") else "Worse"
                
                md_lines.append(f"- **{m_key}**:")
                md_lines.append(f"  - {baseline}: {mean_base:.4f} ± {std_base:.4f}")
                md_lines.append(f"  - {comp}: {mean_comp:.4f} ± {std_comp:.4f}")
                md_lines.append(f"  - p-value: {p:.4e} -> {sig}")
                md_lines.append(f"  - {baseline} is {effect} by {abs(diff):.4f}")
            md_lines.append("")
            
    with open(MD_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"Exported statistical validation to {MD_OUT}")


if __name__ == "__main__":
    run_validation()

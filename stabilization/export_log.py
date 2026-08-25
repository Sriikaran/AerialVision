"""
Per-frame stabilization log writer.

Exports a CSV with one row per track per frame, capturing both the raw
and stabilized values, along with all diagnostic fields. This enables
offline analysis, debugging, and metric computation.
"""

import csv
import os
from pathlib import Path


# CSV columns in order
LOG_FIELDS = [
    "frame_id",
    "track_id",
    # Raw (original DeepSORT)
    "raw_x1", "raw_y1", "raw_x2", "raw_y2",
    "raw_confidence",
    # Stabilized (visualization)
    "smoothed_x1", "smoothed_y1", "smoothed_x2", "smoothed_y2",
    "smoothed_confidence",
    # Motion diagnostics
    "velocity_x", "velocity_y",
    "kalman_pred_x1", "kalman_pred_y1", "kalman_pred_x2", "kalman_pred_y2",
    "innovation_x", "innovation_y",
    # Quality
    "stabilization_confidence",
    "is_ghost",
    "strategy",
    "latency_us",
]


class StabilizationLogWriter:
    """
    Incremental CSV writer for stabilization logs.

    Usage:
        writer = StabilizationLogWriter("reports/stabilization_log.csv")
        writer.open()
        for frame in ...:
            writer.write_frame(frame_idx, stable_tracks, latency_us)
        writer.close()
    """

    def __init__(self, output_path: str):
        self.output_path = output_path
        self._file = None
        self._writer = None

    def open(self) -> None:
        os.makedirs(os.path.dirname(self.output_path) if os.path.dirname(self.output_path) else ".", exist_ok=True)
        self._file   = open(self.output_path, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=LOG_FIELDS)
        self._writer.writeheader()

    def write_frame(self, frame_id: int, stable_tracks: list[dict],
                    latency_us: float = 0.0) -> None:
        """Write all tracks for one frame."""
        for t in stable_tracks:
            raw_bbox     = t.get("raw_bbox", t["bbox"])
            smooth_bbox  = t["bbox"]
            kf_bbox      = t.get("kalman_prediction") or [0, 0, 0, 0]
            innov        = t.get("innovation", [0.0, 0.0])
            velocity     = t.get("velocity", [0.0, 0.0])

            row = {
                "frame_id":     frame_id,
                "track_id":     t["track_id"],
                # Raw
                "raw_x1":       f"{raw_bbox[0]:.2f}",
                "raw_y1":       f"{raw_bbox[1]:.2f}",
                "raw_x2":       f"{raw_bbox[2]:.2f}",
                "raw_y2":       f"{raw_bbox[3]:.2f}",
                "raw_confidence": f"{t.get('raw_score', t.get('score', 0.0)):.4f}",
                # Smoothed
                "smoothed_x1":  f"{smooth_bbox[0]:.2f}",
                "smoothed_y1":  f"{smooth_bbox[1]:.2f}",
                "smoothed_x2":  f"{smooth_bbox[2]:.2f}",
                "smoothed_y2":  f"{smooth_bbox[3]:.2f}",
                "smoothed_confidence": f"{t.get('score', 0.0):.4f}",
                # Motion
                "velocity_x":   f"{velocity[0]:.3f}",
                "velocity_y":   f"{velocity[1]:.3f}",
                "kalman_pred_x1": f"{kf_bbox[0]:.2f}",
                "kalman_pred_y1": f"{kf_bbox[1]:.2f}",
                "kalman_pred_x2": f"{kf_bbox[2]:.2f}",
                "kalman_pred_y2": f"{kf_bbox[3]:.2f}",
                "innovation_x": f"{innov[0]:.3f}",
                "innovation_y": f"{innov[1]:.3f}",
                # Quality
                "stabilization_confidence": f"{t.get('stabilization_confidence', 0.0):.4f}",
                "is_ghost":     int(t.get("is_ghost", False)),
                "strategy":     t.get("stabilization_strategy", "unknown"),
                "latency_us":   f"{latency_us:.2f}",
            }
            self._writer.writerow(row)

    def close(self) -> None:
        if self._file:
            self._file.close()
            self._file = None

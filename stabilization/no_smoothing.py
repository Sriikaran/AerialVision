"""
NoSmoothing — pass-through baseline strategy.

Returns raw DeepSORT output with the enriched dual-field schema.
No numerical processing is performed; this is the ablation baseline.
"""

import time
from stabilization.base import StabilizationStrategy


class NoSmoothing(StabilizationStrategy):
    """
    Pass-through strategy. Adds required schema fields but does zero smoothing.
    Used as the ablation baseline (column 0 in the comparison table).
    """

    def __init__(self):
        self._total_frames = 0
        self._total_latency_us = 0.0
        self._max_latency_us = 0.0

    @property
    def name(self) -> str:
        return "no_smoothing"

    def process_tracks(self, raw_tracks: list[dict], frame_idx: int) -> list[dict]:
        t0 = time.perf_counter_ns()

        result = []
        for t in raw_tracks:
            bbox = list(t["bbox"])
            score = float(t.get("score", 0.0))
            age   = int(t.get("age", 1))

            result.append({
                # Originals
                "track_id":                  t["track_id"],
                "raw_bbox":                  bbox,
                "raw_score":                 score,
                "label":                     t.get("label", "Aerial Object"),
                "class_id":                  t.get("class_id", 0),
                "age":                       age,
                # Stabilized (same as raw)
                "bbox":                      bbox,
                "score":                     score,
                # Diagnostics
                "velocity":                  [0.0, 0.0],
                "kalman_prediction":         None,
                "stabilization_confidence":  min(1.0, age / 20.0),
                "stabilization_strategy":    self.name,
                "is_ghost":                  False,
            })

        elapsed_us = (time.perf_counter_ns() - t0) / 1_000.0
        self._total_latency_us += elapsed_us
        self._max_latency_us = max(self._max_latency_us, elapsed_us)
        self._total_frames += 1

        return result

    def reset(self, track_id: int) -> None:
        pass  # No state to reset

    def get_benchmark(self) -> dict:
        avg = (self._total_latency_us / self._total_frames
               if self._total_frames > 0 else 0.0)
        return {
            "strategy":       self.name,
            "total_frames":   self._total_frames,
            "avg_latency_us": avg,
            "max_latency_us": self._max_latency_us,
            "ghost_frames":   0,
            "resets":         0,
        }

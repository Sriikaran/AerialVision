"""
Smoothness metrics utilities.

Computes jerk, acceleration, pixel displacement/frame, area variance,
aspect-ratio variance, and confidence variance from a sequence of track dicts.
"""

import math
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrackMetrics:
    """Per-track smoothness metrics."""
    track_id: int
    strategy: str
    n_frames: int = 0

    # Raw series
    centers:     list = field(default_factory=list)  # list of (cx, cy)
    areas:       list = field(default_factory=list)  # list of w*h
    aspects:     list = field(default_factory=list)  # list of w/h
    scores:      list = field(default_factory=list)  # list of float
    ghost_count: int  = 0

    # Computed (filled by .compute())
    center_displacement_mean: float = 0.0
    center_displacement_std:  float = 0.0
    acceleration_mean:        float = 0.0
    jerk_mean:                float = 0.0
    smoothness_index:         float = 0.0   # mean |2nd derivative of center|
    lag_index:                float = 0.0   # estimated frames of lag vs raw
    area_variance:            float = 0.0
    aspect_variance:          float = 0.0
    conf_variance:            float = 0.0
    ghost_ratio:              float = 0.0

    def update(self, cx: float, cy: float, w: float, h: float,
               score: float, is_ghost: bool) -> None:
        self.centers.append((cx, cy))
        self.areas.append(w * h)
        self.aspects.append(w / h if h > 1e-6 else 1.0)
        self.scores.append(score)
        if is_ghost:
            self.ghost_count += 1
        self.n_frames += 1

    def compute(self) -> "TrackMetrics":
        """Compute all metrics from the accumulated series."""
        if len(self.centers) < 2:
            return self

        centers = np.array(self.centers)
        displacements = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        self.center_displacement_mean = float(np.mean(displacements))
        self.center_displacement_std  = float(np.std(displacements))

        # Acceleration = |velocity[t] - velocity[t-1]|
        if len(displacements) >= 2:
            accel = np.abs(np.diff(displacements))
            self.acceleration_mean = float(np.mean(accel))

            # Jerk = |accel[t] - accel[t-1]|
            if len(accel) >= 2:
                jerk = np.abs(np.diff(accel))
                self.jerk_mean = float(np.mean(jerk))

        # Smoothness Index — mean second derivative magnitude (lower = smoother)
        if len(centers) >= 3:
            # 2nd derivative: x[t] - 2*x[t-1] + x[t-2]
            second_deriv = centers[2:] - 2 * centers[1:-1] + centers[:-2]
            self.smoothness_index = float(np.mean(np.linalg.norm(second_deriv, axis=1)))

        # Lag Index — estimated frames lag vs own velocity
        # Approximate: ratio of EMA-filtered displacement std to raw displacement
        # (a lagging filter shows less std than the raw signal)
        self.lag_index = float(self.center_displacement_std /
                               (self.center_displacement_mean + 1e-6))

        self.area_variance   = float(np.var(self.areas))
        self.aspect_variance = float(np.var(self.aspects))
        self.conf_variance   = float(np.var(self.scores))
        self.ghost_ratio     = self.ghost_count / max(1, self.n_frames)

        return self

    def to_dict(self) -> dict:
        return {
            "track_id":                  self.track_id,
            "strategy":                  self.strategy,
            "n_frames":                  self.n_frames,
            "center_displacement_mean":  self.center_displacement_mean,
            "center_displacement_std":   self.center_displacement_std,
            "acceleration_mean":         self.acceleration_mean,
            "jerk_mean":                 self.jerk_mean,
            "smoothness_index":          self.smoothness_index,
            "lag_index":                 self.lag_index,
            "area_variance":             self.area_variance,
            "aspect_variance":           self.aspect_variance,
            "conf_variance":             self.conf_variance,
            "ghost_ratio":               self.ghost_ratio,
        }


class SmoothnessMetrics:
    """
    Accumulator for smoothness metrics across multiple tracks and frames.

    Usage:
        metrics = SmoothnessMetrics(strategy_name="kalman_ema")
        for frame in ...:
            for track in stable_tracks:
                metrics.update(track)
        summary = metrics.summary()
    """

    def __init__(self, strategy_name: str):
        self.strategy = strategy_name
        self._tracks: dict[int, TrackMetrics] = {}

    def update(self, track: dict) -> None:
        tid = track["track_id"]
        if tid not in self._tracks:
            self._tracks[tid] = TrackMetrics(track_id=tid, strategy=self.strategy)
        t = self._tracks[tid]
        x1, y1, x2, y2 = track["bbox"]
        w, h = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        t.update(cx, cy, w, h, track.get("score", 0.0), track.get("is_ghost", False))

    def compute_all(self) -> list[TrackMetrics]:
        return [t.compute() for t in self._tracks.values()]

    def summary(self) -> dict:
        """Aggregate metrics across all tracks."""
        computed = self.compute_all()
        if not computed:
            return {"strategy": self.strategy, "n_tracks": 0}

        def _mean(key):
            vals = [getattr(t, key) for t in computed]
            return float(np.mean(vals)) if vals else 0.0

        return {
            "strategy":                       self.strategy,
            "n_tracks":                       len(computed),
            "total_frames":                   sum(t.n_frames for t in computed),
            "center_displacement_mean":        _mean("center_displacement_mean"),
            "center_displacement_std":         _mean("center_displacement_std"),
            "acceleration_mean":               _mean("acceleration_mean"),
            "jerk_mean":                       _mean("jerk_mean"),
            "area_variance":                   _mean("area_variance"),
            "aspect_variance":                 _mean("aspect_variance"),
            "conf_variance":                   _mean("conf_variance"),
            "ghost_ratio":                     _mean("ghost_ratio"),
        }

    def per_track_dicts(self) -> list[dict]:
        return [t.compute().to_dict() for t in self._tracks.values()]

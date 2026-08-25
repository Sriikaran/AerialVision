"""
OneEuroStabilizer — Frequency-adaptive 1€ Filter stabilization strategy.

Reference: Casiez, G., Roussel, N., & Vogel, D. (2012).
  "1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems"
  CHI 2012.

Key property:
  - When object moves slowly → low cutoff frequency → heavy smoothing (no jitter)
  - When object moves fast  → high cutoff frequency → less lag (follows motion)

This self-adjusting property makes it particularly well-suited for drones:
  - During hover → lock-on stability
  - During maneuvers → responsive tracking with minimal lag

Per-track state: separate 1€ filters for cx, cy, w, h.
Confidence: handled by EMA (1€ not applicable to bounded scalar with no velocity).
"""

import time
import math
import numpy as np
from dataclasses import dataclass, field
from stabilization.base import StabilizationStrategy


# ============================================================
# 1€ Filter implementation (scalar)
# ============================================================

class LowPassFilter:
    """Simple first-order low-pass filter for scalar signals."""
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.y: float | None = None

    def filter(self, value: float, alpha: float | None = None) -> float:
        a = alpha if alpha is not None else self.alpha
        if self.y is None:
            self.y = value
        else:
            self.y = a * value + (1.0 - a) * self.y
        return self.y

    @property
    def last_value(self) -> float | None:
        return self.y


class OneEuroFilter:
    """
    1€ filter for a single scalar axis.

    Args:
        freq:       sampling frequency (fps)
        min_cutoff: minimum cutoff frequency (Hz) — controls smoothing at rest
        beta:       cutoff slope — how quickly cutoff increases with velocity
        d_cutoff:   cutoff for derivative (set fixed, usually 1.0 Hz)
    """

    def __init__(self, freq: float, min_cutoff: float = 1.0,
                 beta: float = 0.0, d_cutoff: float = 1.0):
        self.freq       = freq
        self.min_cutoff = min_cutoff
        self.beta       = beta
        self.d_cutoff   = d_cutoff
        self.x_filter   = LowPassFilter()
        self.dx_filter  = LowPassFilter()
        self.last_value: float | None = None

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        te  = 1.0 / freq
        return 1.0 / (1.0 + tau / te)

    def filter(self, value: float) -> float:
        # Estimate derivative
        if self.last_value is None:
            dx = 0.0
        else:
            dx = (value - self.last_value) * self.freq
        self.last_value = value

        # Smooth derivative
        alpha_d = self._alpha(self.d_cutoff, self.freq)
        dx_hat  = self.dx_filter.filter(dx, alpha_d)

        # Adaptive cutoff based on velocity magnitude
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        alpha  = self._alpha(cutoff, self.freq)

        return self.x_filter.filter(value, alpha)


# ============================================================
# Per-track state
# ============================================================

@dataclass
class OneEuroState:
    track_id: int
    freq:     float

    # Per-axis 1€ filters
    f_cx: OneEuroFilter = field(default=None)
    f_cy: OneEuroFilter = field(default=None)
    f_w:  OneEuroFilter = field(default=None)
    f_h:  OneEuroFilter = field(default=None)

    # EMA confidence
    conf_ema:    float = 0.0
    velocity_x:  float = 0.0
    velocity_y:  float = 0.0
    last_cx:     float = 0.0
    last_cy:     float = 0.0

    missed_frames: int  = 0
    consecutive:   int  = 0
    last_frame:    int  = -1
    conf_history:  list = field(default_factory=list)
    initialized:   bool = False

    def __post_init__(self):
        pass

    def init_filters(self, min_cutoff: float, beta: float, d_cutoff: float):
        self.f_cx = OneEuroFilter(self.freq, min_cutoff, beta, d_cutoff)
        self.f_cy = OneEuroFilter(self.freq, min_cutoff, beta, d_cutoff)
        self.f_w  = OneEuroFilter(self.freq, min_cutoff, beta=0.0, d_cutoff=d_cutoff)
        self.f_h  = OneEuroFilter(self.freq, min_cutoff, beta=0.0, d_cutoff=d_cutoff)


class OneEuroStabilizer(StabilizationStrategy):
    """
    1€ frequency-adaptive filter for visualization stabilization.

    Configuration keys:
        ONE_EURO_MIN_CUTOFF  float  default 0.5   Hz — smoothing intensity at rest
        ONE_EURO_BETA        float  default 0.05  — speed-to-cutoff slope
        ONE_EURO_D_CUTOFF    float  default 1.0   Hz — derivative filter cutoff
        EMA_ALPHA_CONFIDENCE float  default 0.15  — confidence still uses EMA
        MAX_MISSED_FRAMES    int    default 8
        RESET_DISTANCE       float  default 200.0
        RESET_IOU_THR        float  default 0.10
        VIDEO_FPS            float  default 24.0  — needed for 1€ frequency param
    """

    def __init__(self, config: dict):
        self.min_cutoff = config.get("ONE_EURO_MIN_CUTOFF",   0.5)
        self.beta       = config.get("ONE_EURO_BETA",          0.05)
        self.d_cutoff   = config.get("ONE_EURO_D_CUTOFF",      1.0)
        self.alpha_conf = config.get("EMA_ALPHA_CONFIDENCE",   0.15)
        self.max_missed = config.get("MAX_MISSED_FRAMES",       8)
        self.reset_dist = config.get("RESET_DISTANCE",          200.0)
        self.reset_iou  = config.get("RESET_IOU_THR",           0.10)
        self.fps        = config.get("VIDEO_FPS",                24.0)

        self._states: dict[int, OneEuroState] = {}
        self._total_frames   = 0
        self._total_lat_us   = 0.0
        self._max_lat_us     = 0.0
        self._ghost_frames   = 0
        self._resets         = 0

    @property
    def name(self) -> str:
        return "one_euro"

    def _iou(self, a: list, b: list) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
        iw = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
        return inter / ua if ua > 1e-6 else 0.0

    def _trust_score(self, s: OneEuroState) -> float:
        consec_score = min(s.consecutive / 20.0, 1.0)
        if len(s.conf_history) >= 3:
            cv = float(np.std(s.conf_history[-10:])) / (float(np.mean(s.conf_history[-10:])) + 1e-6)
            conf_score = max(0.0, 1.0 - cv * 5.0)
        else:
            conf_score = 0.5
        return float(0.5 * consec_score + 0.5 * conf_score)

    def _state_to_bbox(self, s: OneEuroState) -> list:
        cx = s.f_cx.last_value if s.f_cx.last_value is not None else s.last_cx
        cy = s.f_cy.last_value if s.f_cy.last_value is not None else s.last_cy
        w  = s.f_w.last_value  if s.f_w.last_value  is not None else 1.0
        h  = s.f_h.last_value  if s.f_h.last_value  is not None else 1.0
        return [cx - w/2, cy - h/2, cx + w/2, cy + h/2]

    def process_tracks(self, raw_tracks: list[dict], frame_idx: int) -> list[dict]:
        t0 = time.perf_counter_ns()

        present_ids = {t["track_id"] for t in raw_tracks}
        result = []

        for t in raw_tracks:
            tid   = t["track_id"]
            bbox  = list(t["bbox"])
            score = float(t.get("score", 0.0))
            x1, y1, x2, y2 = bbox
            w, h   = x2 - x1, y2 - y1
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

            if tid not in self._states:
                s = OneEuroState(track_id=tid, freq=self.fps, conf_ema=score,
                                 last_cx=cx, last_cy=cy)
                s.init_filters(self.min_cutoff, self.beta, self.d_cutoff)
                self._states[tid] = s
            else:
                s = self._states[tid]

                # Auto-reset
                dist = math.sqrt((cx - s.last_cx)**2 + (cy - s.last_cy)**2)
                prev_bbox = self._state_to_bbox(s)
                if dist > self.reset_dist and self._iou(prev_bbox, bbox) < self.reset_iou:
                    self.reset(tid)
                    s = OneEuroState(track_id=tid, freq=self.fps, conf_ema=score,
                                     last_cx=cx, last_cy=cy)
                    s.init_filters(self.min_cutoff, self.beta, self.d_cutoff)
                    self._states[tid] = s
                    self._resets += 1

            # Run filters
            fcx = s.f_cx.filter(cx)
            fcy = s.f_cy.filter(cy)
            fw  = s.f_w.filter(w)
            fh  = s.f_h.filter(h)

            s.velocity_x = cx - s.last_cx
            s.velocity_y = cy - s.last_cy
            s.last_cx = cx; s.last_cy = cy
            s.conf_ema += self.alpha_conf * (score - s.conf_ema)
            s.consecutive += 1; s.missed_frames = 0
            s.last_frame = frame_idx
            s.conf_history.append(score)

            stab_bbox = [fcx - fw/2, fcy - fh/2, fcx + fw/2, fcy + fh/2]

            result.append({
                "track_id":                  tid,
                "raw_bbox":                  bbox,
                "raw_score":                 score,
                "label":                     t.get("label", "Aerial Object"),
                "class_id":                  t.get("class_id", 0),
                "age":                       t.get("age", 0),
                "bbox":                      stab_bbox,
                "score":                     float(s.conf_ema),
                "velocity":                  [s.velocity_x, s.velocity_y],
                "kalman_prediction":         None,
                "stabilization_confidence":  self._trust_score(s),
                "stabilization_strategy":    self.name,
                "is_ghost":                  False,
            })

        # Ghost frames
        for tid, s in list(self._states.items()):
            if tid in present_ids:
                continue
            s.missed_frames += 1
            s.consecutive    = 0
            if s.missed_frames <= self.max_missed:
                ghost_bbox = self._state_to_bbox(s)
                ghost_track = {
                    "track_id": tid, "bbox": ghost_bbox, "raw_bbox": ghost_bbox,
                    "score": s.conf_ema, "raw_score": s.conf_ema,
                    "label": "Aerial Object", "class_id": 0, "age": 0,
                }
                result.append({
                    **ghost_track,
                    "velocity":                  [s.velocity_x, s.velocity_y],
                    "kalman_prediction":         None,
                    "stabilization_confidence":  self._trust_score(s) * 0.5,
                    "stabilization_strategy":    self.name,
                    "is_ghost":                  True,
                })
                self._ghost_frames += 1
            else:
                del self._states[tid]

        elapsed_us = (time.perf_counter_ns() - t0) / 1_000.0
        self._total_lat_us += elapsed_us
        self._max_lat_us    = max(self._max_lat_us, elapsed_us)
        self._total_frames += 1

        return result

    def reset(self, track_id: int) -> None:
        if track_id in self._states:
            del self._states[track_id]

    def get_benchmark(self) -> dict:
        avg = self._total_lat_us / self._total_frames if self._total_frames > 0 else 0.0
        return {
            "strategy":       self.name,
            "total_frames":   self._total_frames,
            "avg_latency_us": avg,
            "max_latency_us": self._max_lat_us,
            "ghost_frames":   self._ghost_frames,
            "resets":         self._resets,
        }

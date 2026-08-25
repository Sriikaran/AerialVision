"""
EMAStabilizer — Exponential Moving Average stabilization strategy.

Features:
  - EMA on center (cx, cy) with velocity-aware adaptive alpha
  - EMA on size (w, h) independently
  - EMA on confidence (display only, does not affect detection)
  - Adaptive smoothing: tiny+slow → heavy, large+fast → light
  - Outlier rejection: skip update on position jump or IoU drop
  - Auto-reset on genuine new-object triggers
  - Ghost frame support: continue emitting for MAX_MISSED_FRAMES after miss
  - Trust score: combines consecutive_detections, conf_stability, velocity consistency
"""

import time
import math
import numpy as np
from dataclasses import dataclass, field
from stabilization.base import StabilizationStrategy


@dataclass
class EMATrackState:
    """Per-track EMA state."""
    track_id:        int
    cx_ema:          float = 0.0
    cy_ema:          float = 0.0
    w_ema:           float = 0.0
    h_ema:           float = 0.0
    conf_ema:        float = 0.0
    velocity_x:      float = 0.0
    velocity_y:      float = 0.0
    missed_frames:   int   = 0
    consecutive:     int   = 0
    last_frame:      int   = -1
    conf_history:    list  = field(default_factory=list)
    vel_history:     list  = field(default_factory=list)
    initialized:     bool  = False


class EMAStabilizer(StabilizationStrategy):
    """
    Velocity-aware, adaptive EMA stabilizer.

    Configuration keys (from YAML):
        EMA_ALPHA_POSITION     float  0.0–1.0  base position EMA factor
        EMA_ALPHA_SIZE         float  0.0–1.0  size EMA factor
        EMA_ALPHA_CONFIDENCE   float  0.0–1.0  confidence display EMA factor
        MAX_MISSED_FRAMES      int              ghost frames before track drops
        MAX_POSITION_JUMP      float            pixels; outlier rejection threshold
        SIZE_CHANGE_LIMIT      float            fractional size change; outlier reject
        RESET_DISTANCE         float            pixels; auto-reset trigger
        RESET_IOU_THR          float  0.0–1.0  IoU below this → auto-reset
        ENABLE_OUTLIER_REJECTION bool
        ENABLE_ADAPTIVE_SMOOTHING bool
        REFERENCE_AREA         float            pixels²; area for alpha normalization
    """

    def __init__(self, config: dict):
        self.alpha_pos    = config.get("EMA_ALPHA_POSITION",    0.25)
        self.alpha_size   = config.get("EMA_ALPHA_SIZE",        0.30)
        self.alpha_conf   = config.get("EMA_ALPHA_CONFIDENCE",  0.15)
        self.max_missed   = config.get("MAX_MISSED_FRAMES",     8)
        self.max_jump     = config.get("MAX_POSITION_JUMP",     120.0)
        self.size_limit   = config.get("SIZE_CHANGE_LIMIT",     0.50)
        self.reset_dist   = config.get("RESET_DISTANCE",        200.0)
        self.reset_iou    = config.get("RESET_IOU_THR",         0.10)
        self.do_outlier   = config.get("ENABLE_OUTLIER_REJECTION", True)
        self.do_adaptive  = config.get("ENABLE_ADAPTIVE_SMOOTHING", True)
        self.ref_area     = config.get("REFERENCE_AREA",        40000.0)

        self._states: dict[int, EMATrackState] = {}
        self._total_frames   = 0
        self._total_lat_us   = 0.0
        self._max_lat_us     = 0.0
        self._ghost_frames   = 0
        self._resets         = 0

    @property
    def name(self) -> str:
        return "ema"

    # ------------------------------------------------------------------ helpers

    def _iou(self, a: list, b: list) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
        iw = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
        return inter / ua if ua > 1e-6 else 0.0

    def _adaptive_alpha(self, base_alpha: float, w: float, h: float,
                        vx: float, vy: float) -> float:
        if not self.do_adaptive:
            return base_alpha
        area = w * h
        area_factor = math.sqrt(area / self.ref_area)   # >1 = large, <1 = tiny
        speed = math.sqrt(vx**2 + vy**2) + 1e-6
        speed_factor = min(speed / 30.0, 2.0)           # normalize to ~30 px/fr

        # Tiny + slow → alpha small (heavy smooth); Large + fast → alpha large (light)
        alpha = base_alpha * area_factor * (0.5 + 0.5 * speed_factor)
        return float(np.clip(alpha, 0.05, 0.80))

    def _trust_score(self, state: EMATrackState) -> float:
        # 1. Consecutive detections (max at 20)
        consec_score = min(state.consecutive / 20.0, 1.0)
        # 2. Confidence stability (low variance → high trust)
        if len(state.conf_history) >= 3:
            cv = float(np.std(state.conf_history[-10:])) / (float(np.mean(state.conf_history[-10:])) + 1e-6)
            conf_score = max(0.0, 1.0 - cv * 5.0)
        else:
            conf_score = 0.5
        # 3. Velocity consistency (low jerk → high trust)
        if len(state.vel_history) >= 3:
            vels = np.array(state.vel_history[-10:])
            vel_std = float(np.std(vels))
            vel_score = max(0.0, 1.0 - vel_std / 20.0)
        else:
            vel_score = 0.5
        return float(0.4 * consec_score + 0.3 * conf_score + 0.3 * vel_score)

    # ----------------------------------------------------------- main interface

    def process_tracks(self, raw_tracks: list[dict], frame_idx: int) -> list[dict]:
        t0 = time.perf_counter_ns()

        # Mark which track_ids are present this frame
        present_ids = {t["track_id"] for t in raw_tracks}

        result = []

        # === Process present detections ===
        for t in raw_tracks:
            tid   = t["track_id"]
            bbox  = list(t["bbox"])
            score = float(t.get("score", 0.0))
            x1, y1, x2, y2 = bbox
            w, h  = x2 - x1, y2 - y1
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

            if tid not in self._states:
                # First observation
                s = EMATrackState(track_id=tid,
                                  cx_ema=cx, cy_ema=cy,
                                  w_ema=w,   h_ema=h,
                                  conf_ema=score,
                                  initialized=True)
                self._states[tid] = s
            else:
                s = self._states[tid]

                # --- Auto-reset check ---
                prev_cx, prev_cy = s.cx_ema, s.cy_ema
                dist = math.sqrt((cx - prev_cx)**2 + (cy - prev_cy)**2)
                prev_bbox = [prev_cx - s.w_ema/2, prev_cy - s.h_ema/2,
                             prev_cx + s.w_ema/2, prev_cy + s.h_ema/2]
                iou_val = self._iou(prev_bbox, bbox)

                if dist > self.reset_dist and iou_val < self.reset_iou:
                    self.reset(tid)
                    s.cx_ema  = cx; s.cy_ema  = cy
                    s.w_ema   = w;  s.h_ema   = h
                    s.conf_ema = score
                    s.initialized = True
                    self._resets += 1
                else:
                    # --- Outlier rejection ---
                    if self.do_outlier:
                        if dist > self.max_jump:
                            # Skip position update; accept confidence only
                            s.conf_ema += self.alpha_conf * (score - s.conf_ema)
                            s.consecutive += 1
                            s.missed_frames = 0
                            s.conf_history.append(score)
                            # Still emit with current EMA state
                            stab_bbox = self._ema_to_bbox(s)
                            result.append(self._build_track(t, s, stab_bbox, False))
                            continue

                    # --- Velocity estimation ---
                    s.velocity_x = cx - s.cx_ema
                    s.velocity_y = cy - s.cy_ema
                    speed = math.sqrt(s.velocity_x**2 + s.velocity_y**2)
                    s.vel_history.append(speed)

                    # --- Adaptive alpha ---
                    a_pos  = self._adaptive_alpha(self.alpha_pos,  w, h, s.velocity_x, s.velocity_y)
                    a_size = self._adaptive_alpha(self.alpha_size, w, h, s.velocity_x, s.velocity_y)

                    # --- EMA updates ---
                    s.cx_ema   += a_pos  * (cx    - s.cx_ema)
                    s.cy_ema   += a_pos  * (cy    - s.cy_ema)
                    s.w_ema    += a_size * (w     - s.w_ema)
                    s.h_ema    += a_size * (h     - s.h_ema)
                    s.conf_ema += self.alpha_conf * (score - s.conf_ema)

            s.missed_frames = 0
            s.consecutive  += 1
            s.last_frame    = frame_idx
            s.conf_history.append(score)

            stab_bbox = self._ema_to_bbox(s)
            result.append(self._build_track(t, s, stab_bbox, False))

        # === Ghost frames for missed tracks ===
        for tid, s in list(self._states.items()):
            if tid in present_ids:
                continue
            s.missed_frames  += 1
            s.consecutive     = 0
            if s.missed_frames <= self.max_missed:
                # Emit ghost at last EMA position
                ghost_bbox = self._ema_to_bbox(s)
                ghost_track = {
                    "track_id":  tid,
                    "bbox":      ghost_bbox,
                    "raw_bbox":  ghost_bbox,
                    "score":     s.conf_ema,
                    "raw_score": s.conf_ema,
                    "label":     "Aerial Object",
                    "class_id":  0,
                    "age":       s.consecutive,
                }
                result.append(self._build_track(ghost_track, s, ghost_bbox, True))
                self._ghost_frames += 1
            else:
                del self._states[tid]

        elapsed_us = (time.perf_counter_ns() - t0) / 1_000.0
        self._total_lat_us += elapsed_us
        self._max_lat_us    = max(self._max_lat_us, elapsed_us)
        self._total_frames += 1

        return result

    def _ema_to_bbox(self, s: EMATrackState) -> list:
        hw = s.w_ema / 2.0; hh = s.h_ema / 2.0
        return [s.cx_ema - hw, s.cy_ema - hh,
                s.cx_ema + hw, s.cy_ema + hh]

    def _build_track(self, raw_t: dict, s: EMATrackState,
                     stab_bbox: list, is_ghost: bool) -> dict:
        return {
            "track_id":                  s.track_id,
            "raw_bbox":                  list(raw_t.get("raw_bbox", raw_t["bbox"])),
            "raw_score":                 float(raw_t.get("raw_score", raw_t.get("score", 0.0))),
            "label":                     raw_t.get("label", "Aerial Object"),
            "class_id":                  raw_t.get("class_id", 0),
            "age":                       raw_t.get("age", 0),
            "bbox":                      stab_bbox,
            "score":                     float(s.conf_ema),
            "velocity":                  [s.velocity_x, s.velocity_y],
            "kalman_prediction":         None,
            "stabilization_confidence":  self._trust_score(s),
            "stabilization_strategy":    self.name,
            "is_ghost":                  is_ghost,
        }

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

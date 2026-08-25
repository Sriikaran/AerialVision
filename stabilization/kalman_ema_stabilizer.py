"""
KalmanEMAStabilizer — Lightweight per-track Kalman Filter + EMA confidence.

State vector: [cx, cy, vx, vy]  (constant velocity model)
Measurement:  [cx, cy]

On detection present:  predict() → update(measurement) → EMA confidence
On missed frame:       predict() only → ghost box from prediction (smoother ghost)

All EMAStabilizer features (outlier reject, auto-reset, ghost, trust score)
are preserved and the Kalman prediction is also stored in the track dict.
"""

import time
import math
import numpy as np
from dataclasses import dataclass, field
from stabilization.base import StabilizationStrategy
from stabilization.motion_model import build_motion_model, KFMatrices


@dataclass
class KFState:
    """Kalman filter state for a single track."""
    track_id: int

    # KFMatrices holds x and P; managed by the MotionModel
    km: KFMatrices = None

    # EMA state
    w_ema:    float = 0.0
    h_ema:    float = 0.0
    conf_ema: float = 0.0

    # Bookkeeping
    missed_frames: int   = 0
    consecutive:   int   = 0
    last_frame:    int   = -1
    conf_history:  list  = field(default_factory=list)
    vel_history:   list  = field(default_factory=list)
    initialized:   bool  = False


class KalmanEMAStabilizer(StabilizationStrategy):
    """
    Lightweight 4-state Kalman filter per track + EMA for confidence and size.

    Kalman model:
        F (transition)  = [[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]]
        H (observation) = [[1,0,0,0],[0,1,0,0]]
        Q (process noise)      — controls how much we trust the motion model
        R (measurement noise)  — controls how much we trust the detector

    Configuration keys:
        KALMAN_MOTION_MODEL      str    "constant_velocity" | "constant_accel"  default: "constant_velocity"
        KALMAN_PROCESS_NOISE     float  default 2.0
        KALMAN_MEASUREMENT_NOISE float  default 4.0
        (all EMAStabilizer keys also apply)
    """

    def __init__(self, config: dict):
        self.alpha_size   = config.get("EMA_ALPHA_SIZE",        0.30)
        self.alpha_conf   = config.get("EMA_ALPHA_CONFIDENCE",  0.15)
        self.max_missed   = config.get("MAX_MISSED_FRAMES",     8)
        self.max_jump     = config.get("MAX_POSITION_JUMP",     120.0)
        self.reset_dist   = config.get("RESET_DISTANCE",        200.0)
        self.reset_iou    = config.get("RESET_IOU_THR",         0.10)
        self.do_outlier   = config.get("ENABLE_OUTLIER_REJECTION", True)
        self.do_adaptive  = config.get("ENABLE_ADAPTIVE_SMOOTHING", True)
        self.ref_area     = config.get("REFERENCE_AREA",        40000.0)
        r_noise           = config.get("KALMAN_MEASUREMENT_NOISE", 4.0)

        # Build the motion model from config
        model_name = config.get("KALMAN_MOTION_MODEL", "constant_velocity")
        self.motion_model = build_motion_model(model_name, config)
        self.R = np.eye(2) * r_noise
        print(f"[KalmanEMA] Motion model: {self.motion_model.name}")

        self._states: dict[int, KFState] = {}
        self._total_frames   = 0
        self._total_lat_us   = 0.0
        self._max_lat_us     = 0.0
        self._ghost_frames   = 0
        self._resets         = 0

    @property
    def name(self) -> str:
        return "kalman_ema"

    # ------------------------------------------------------------------ KF ops

    def _kf_predict(self, s: KFState):
        s.km = self.motion_model.predict(s.km)

    def _kf_update(self, s: KFState, meas_cx: float, meas_cy: float):
        s.km, innovation = self.motion_model.update(s.km, meas_cx, meas_cy, self.R)
        return innovation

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

    def _adaptive_size_alpha(self, w: float, h: float, vx: float, vy: float) -> float:
        if not self.do_adaptive:
            return self.alpha_size
        area = w * h
        area_factor = math.sqrt(area / self.ref_area)
        speed = math.sqrt(vx**2 + vy**2) + 1e-6
        speed_factor = min(speed / 30.0, 2.0)
        alpha = self.alpha_size * area_factor * (0.5 + 0.5 * speed_factor)
        return float(np.clip(alpha, 0.05, 0.80))

    def _trust_score(self, s: KFState, innovation_norm: float) -> float:
        consec_score = min(s.consecutive / 20.0, 1.0)
        if len(s.conf_history) >= 3:
            cv = float(np.std(s.conf_history[-10:])) / (float(np.mean(s.conf_history[-10:])) + 1e-6)
            conf_score = max(0.0, 1.0 - cv * 5.0)
        else:
            conf_score = 0.5
        innov_score = max(0.0, 1.0 - innovation_norm / 50.0)
        return float(0.4 * consec_score + 0.3 * conf_score + 0.3 * innov_score)

    def _kf_to_bbox(self, s: KFState) -> list:
        cx, cy = self.motion_model.get_position(s.km)
        hw = s.w_ema / 2.0; hh = s.h_ema / 2.0
        return [cx - hw, cy - hh, cx + hw, cy + hh]

    # ----------------------------------------------------------- main interface

    def process_tracks(self, raw_tracks: list[dict], frame_idx: int) -> list[dict]:
        t0 = time.perf_counter_ns()

        present_ids = {t["track_id"] for t in raw_tracks}
        result = []

        # === Process present detections ===
        for t in raw_tracks:
            tid   = t["track_id"]
            bbox  = list(t["bbox"])
            score = float(t.get("score", 0.0))
            x1, y1, x2, y2 = bbox
            w, h   = x2 - x1, y2 - y1
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

            if tid not in self._states:
                s = KFState(track_id=tid, w_ema=w, h_ema=h, conf_ema=score)
                s.km = self.motion_model.init_state(cx, cy)
                s.initialized = True
                self._states[tid] = s
                innovation = np.zeros(2)
            else:
                s = self._states[tid]

                # --- Kalman predict ---
                self._kf_predict(s)
                pred_cx, pred_cy = self.motion_model.get_position(s.km)
                kf_prior_bbox = self._kf_to_bbox(s)

                # --- Auto-reset check ---
                dist = math.sqrt((cx - pred_cx)**2 + (cy - pred_cy)**2)
                prev_bbox = kf_prior_bbox
                iou_val = self._iou(prev_bbox, bbox)

                if dist > self.reset_dist and iou_val < self.reset_iou:
                    self.reset(tid)
                    s = KFState(track_id=tid, w_ema=w, h_ema=h, conf_ema=score)
                    s.km = self.motion_model.init_state(cx, cy)
                    s.initialized = True
                    self._states[tid] = s
                    innovation = np.zeros(2)
                    self._resets += 1
                else:
                    # --- Outlier rejection ---
                    if self.do_outlier and dist > self.max_jump:
                        stab_bbox = self._kf_to_bbox(s)
                        s.conf_ema += self.alpha_conf * (score - s.conf_ema)
                        s.consecutive += 1; s.missed_frames = 0
                        result.append(self._build_track(t, s, stab_bbox, False, np.zeros(2), kf_prior_bbox))
                        continue

                    # --- Kalman update ---
                    innovation = self._kf_update(s, cx, cy)

                    # --- Size EMA ---
                    vx, vy = self.motion_model.get_velocity(s.km)
                    a_size = self._adaptive_size_alpha(w, h, vx, vy)
                    s.w_ema += a_size * (w - s.w_ema)
                    s.h_ema += a_size * (h - s.h_ema)

            s.conf_ema += self.alpha_conf * (score - s.conf_ema)
            s.missed_frames = 0
            s.consecutive  += 1
            s.last_frame    = frame_idx
            s.conf_history.append(score)
            s.vel_history.append(math.sqrt(sum(v**2 for v in self.motion_model.get_velocity(s.km))))

            kf_prior_bbox = self._kf_to_bbox(s)
            stab_bbox = self._kf_to_bbox(s)
            result.append(self._build_track(t, s, stab_bbox, False, innovation, kf_prior_bbox))

        # === Ghost frames for missed tracks ===
        for tid, s in list(self._states.items()):
            if tid in present_ids:
                continue
            s.missed_frames += 1
            s.consecutive    = 0
            if s.missed_frames <= self.max_missed:
                # Predict only (no update)
                self._kf_predict(s)
                ghost_bbox = self._kf_to_bbox(s)
                vx, vy = self.motion_model.get_velocity(s.km)
                ghost_track = {
                    "track_id": tid, "bbox": ghost_bbox,
                    "raw_bbox": ghost_bbox, "score": s.conf_ema,
                    "raw_score": s.conf_ema, "label": "Aerial Object",
                    "class_id": 0, "age": s.consecutive,
                }
                result.append(self._build_track(ghost_track, s, ghost_bbox, True,
                                                np.zeros(2), ghost_bbox))
                self._ghost_frames += 1
            else:
                del self._states[tid]

        elapsed_us = (time.perf_counter_ns() - t0) / 1_000.0
        self._total_lat_us += elapsed_us
        self._max_lat_us    = max(self._max_lat_us, elapsed_us)
        self._total_frames += 1

        return result

    def _build_track(self, raw_t: dict, s: KFState, stab_bbox: list,
                     is_ghost: bool, innovation: np.ndarray,
                     kf_prior_bbox: list) -> dict:
        innov_norm = float(np.linalg.norm(innovation))
        vx, vy = self.motion_model.get_velocity(s.km)
        return {
            "track_id":                  s.track_id,
            "raw_bbox":                  list(raw_t.get("raw_bbox", raw_t["bbox"])),
            "raw_score":                 float(raw_t.get("raw_score", raw_t.get("score", 0.0))),
            "label":                     raw_t.get("label", "Aerial Object"),
            "class_id":                  raw_t.get("class_id", 0),
            "age":                       raw_t.get("age", 0),
            "bbox":                      stab_bbox,
            "score":                     float(s.conf_ema),
            "velocity":                  [float(vx), float(vy)],
            "kalman_prediction":         kf_prior_bbox,
            "innovation":                [float(innovation[0]), float(innovation[1])],
            "stabilization_confidence":  self._trust_score(s, innov_norm),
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

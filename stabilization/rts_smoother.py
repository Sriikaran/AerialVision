"""
RTSSmoother — Rauch-Tung-Striebel offline smoother.

For recorded video only. Uses all future frames to compute the theoretically
optimal smoothed track, which is impossible in real-time but produces
exceptional quality for post-processed analysis or publication figures.

Algorithm:
  1. Forward pass: standard Kalman filter (identical to KalmanEMAStabilizer)
     Stores (x_pred, P_pred, x_filt, P_filt) for every frame.
  2. Backward pass: RTS recursion from the last frame to the first.
     x_smooth[t] = x_filt[t] + G[t] @ (x_smooth[t+1] - x_pred[t+1])
     where G[t] = P_filt[t] @ F.T @ inv(P_pred[t+1])  (smoother gain)

Reference:
  Simo Sarkka (2013). Bayesian Filtering and Smoothing. Cambridge.

Usage (offline mode):
    smoother = RTSSmoother(config)
    # First pass: collect all tracks frame by frame
    for frame_idx, raw_tracks in enumerate(all_frames):
        smoother.accumulate(raw_tracks, frame_idx)
    # Second pass: run RTS backward sweep
    smoothed_by_frame = smoother.smooth_all()
    # smoothed_by_frame[frame_idx] -> list[dict] (same schema as other strategies)
"""

import math
import numpy as np
from dataclasses import dataclass, field
from stabilization.motion_model import build_motion_model, KFMatrices


@dataclass
class RTSFrameRecord:
    """Stores one Kalman forward-pass result for one track in one frame."""
    frame_idx:  int
    track_id:   int
    x_pred:     np.ndarray
    P_pred:     np.ndarray
    x_filt:     np.ndarray
    P_filt:     np.ndarray
    w_ema:      float
    h_ema:      float
    conf:       float
    is_ghost:   bool


class RTSSmoother:
    """
    Offline RTS smoother. NOT compatible with real-time use.

    Call .accumulate() once per frame (forward pass), then
    call .smooth_all() after the full video to run the backward pass.
    """

    def __init__(self, config: dict):
        model_name = config.get("RTS_MOTION_MODEL",
                                config.get("KALMAN_MOTION_MODEL", "constant_velocity"))
        self.motion_model = build_motion_model(model_name, config)
        r_noise = config.get("KALMAN_MEASUREMENT_NOISE", 4.0)
        self.R = np.eye(2) * r_noise
        self.alpha_size = config.get("EMA_ALPHA_SIZE", 0.30)
        self.alpha_conf = config.get("EMA_ALPHA_CONFIDENCE", 0.15)
        self.max_missed = config.get("MAX_MISSED_FRAMES", 8)

        # Per-track forward records: track_id -> [RTSFrameRecord, ...]
        self._records: dict[int, list[RTSFrameRecord]] = {}
        # Per-track current KF state
        self._kf_states: dict[int, KFMatrices] = {}
        self._ema_w: dict[int, float] = {}
        self._ema_h: dict[int, float] = {}
        self._ema_conf: dict[int, float] = {}
        self._missed: dict[int, int] = {}

    def accumulate(self, raw_tracks: list[dict], frame_idx: int) -> None:
        """
        Forward Kalman pass for one frame. Must be called in frame order.
        """
        present_ids = {t["track_id"] for t in raw_tracks}

        for t in raw_tracks:
            tid   = t["track_id"]
            bbox  = t["bbox"]
            x1,y1,x2,y2 = bbox
            cx,cy = (x1+x2)/2, (y1+y2)/2
            w, h  = x2-x1, y2-y1
            score = float(t.get("score", 0.75))

            if tid not in self._kf_states:
                km = self.motion_model.init_state(cx, cy)
                self._kf_states[tid] = km
                self._ema_w[tid]    = w
                self._ema_h[tid]    = h
                self._ema_conf[tid] = score
                self._missed[tid]   = 0
                self._records[tid]  = []
                x_pred, P_pred = km.x.copy(), km.P.copy()
            else:
                km_pred = self.motion_model.predict(self._kf_states[tid])
                x_pred, P_pred = km_pred.x.copy(), km_pred.P.copy()
                km_filt, _ = self.motion_model.update(km_pred, cx, cy, self.R)
                self._kf_states[tid] = km_filt

            km_filt = self._kf_states[tid]
            self._ema_w[tid]    += self.alpha_size * (w - self._ema_w[tid])
            self._ema_h[tid]    += self.alpha_size * (h - self._ema_h[tid])
            self._ema_conf[tid] += self.alpha_conf * (score - self._ema_conf[tid])
            self._missed[tid]    = 0

            self._records.setdefault(tid, []).append(RTSFrameRecord(
                frame_idx=frame_idx, track_id=tid,
                x_pred=x_pred, P_pred=P_pred,
                x_filt=km_filt.x.copy(), P_filt=km_filt.P.copy(),
                w_ema=self._ema_w[tid], h_ema=self._ema_h[tid],
                conf=self._ema_conf[tid], is_ghost=False,
            ))

        # Ghost frames for missed tracks
        for tid, km in list(self._kf_states.items()):
            if tid in present_ids:
                continue
            self._missed[tid] = self._missed.get(tid, 0) + 1
            if self._missed[tid] > self.max_missed:
                continue
            km_pred = self.motion_model.predict(km)
            self._kf_states[tid] = km_pred
            self._records.setdefault(tid, []).append(RTSFrameRecord(
                frame_idx=frame_idx, track_id=tid,
                x_pred=km_pred.x.copy(), P_pred=km_pred.P.copy(),
                x_filt=km_pred.x.copy(), P_filt=km_pred.P.copy(),
                w_ema=self._ema_w.get(tid, 10.0), h_ema=self._ema_h.get(tid, 10.0),
                conf=self._ema_conf.get(tid, 0.5), is_ghost=True,
            ))

    def smooth_all(self) -> dict[int, list[dict]]:
        """
        Backward RTS sweep across all accumulated frames.

        Returns:
            Dict mapping frame_idx -> list of smoothed track dicts.
        """
        smoothed_by_frame: dict[int, list[dict]] = {}
        F = self.motion_model.F

        for tid, records in self._records.items():
            if len(records) < 2:
                continue

            # Backward pass
            n = len(records)
            x_smooth = [None] * n
            P_smooth = [None] * n
            x_smooth[-1] = records[-1].x_filt.copy()
            P_smooth[-1] = records[-1].P_filt.copy()

            for k in range(n - 2, -1, -1):
                rec   = records[k]
                rec_n = records[k + 1]
                G = rec.P_filt @ F.T @ np.linalg.inv(rec_n.P_pred + 1e-9 * np.eye(F.shape[0]))
                x_smooth[k] = rec.x_filt + G @ (x_smooth[k+1] - rec_n.x_pred)
                P_smooth[k] = rec.P_filt + G @ (P_smooth[k+1] - rec_n.P_pred) @ G.T

            # Build output dicts
            for k, rec in enumerate(records):
                cx, cy = float(x_smooth[k][0]), float(x_smooth[k][1])
                vx, vy = float(x_smooth[k][2]), float(x_smooth[k][3])
                hw, hh = rec.w_ema / 2, rec.h_ema / 2
                bbox = [cx-hw, cy-hh, cx+hw, cy+hh]

                track_dict = {
                    "track_id":                  rec.track_id,
                    "bbox":                      bbox,
                    "raw_bbox":                  bbox,
                    "score":                     rec.conf,
                    "raw_score":                 rec.conf,
                    "label":                     "Aerial Object",
                    "class_id":                  0,
                    "age":                       10,
                    "is_ghost":                  rec.is_ghost,
                    "velocity":                  [vx, vy],
                    "kalman_prediction":         None,
                    "stabilization_confidence":  1.0,  # RTS is optimal
                    "stabilization_strategy":    "rts_smoother",
                }
                f_idx = rec.frame_idx
                smoothed_by_frame.setdefault(f_idx, []).append(track_dict)

        return smoothed_by_frame

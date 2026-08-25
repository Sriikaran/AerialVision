#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════╗
║               AERIAL VISION — Production Surveillance              ║
║          Single-Class Aerial Object Detection & Tracking           ║
╚══════════════════════════════════════════════════════════════════════╝

Usage:
    python production_detector.py ^
        --source "drone flying video.mp4" ^
        --weights work_dirs/master_dataset_baseline/best_coco_bbox_mAP_epoch_12.pth ^
        --mode production

All detections are unified as "Aerial Object".
Outputs are saved to outputs/run_YYYY_MM_DD_HH_MM_SS/

Author : Sriikaran
Model  : Swin Transformer (Faster R-CNN backbone)
Engine : MMDetection 3.x
Tracker: DeepSORT
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import platform
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

# ═══════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════

CLASS_NAME = "Aerial Object"
CLASS_ID = 0
VERSION = "1.0.0"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}

# ── Color palette for tracked objects (BGR) ───────────────────────────
TRACK_COLORS = [
    (0, 220, 100),    # green
    (220, 160, 0),    # teal
    (0, 140, 255),    # orange
    (200, 80, 200),   # purple
    (0, 200, 255),    # yellow
    (255, 100, 100),  # light blue
    (100, 255, 200),  # mint
    (80, 80, 255),    # red
    (255, 200, 0),    # cyan
    (150, 100, 255),  # salmon
    (0, 255, 180),    # lime
    (255, 150, 150),  # periwinkle
]

STATS_BG_COLOR = (20, 20, 20)
STATS_TEXT_COLOR = (220, 220, 220)
STATS_ACCENT_COLOR = (0, 200, 120)


# ═══════════════════════════════════════════════════════════════════════
# Drawing Utilities
# ═══════════════════════════════════════════════════════════════════════

def get_track_color(track_id: int) -> tuple[int, int, int]:
    """Return a unique BGR color for a given track ID."""
    return TRACK_COLORS[track_id % len(TRACK_COLORS)]


def draw_rounded_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    radius: int = 8,
) -> None:
    """Draw a rectangle with rounded corners onto img (in-place)."""
    x1, y1 = pt1
    x2, y2 = pt2
    r = min(radius, abs(x2 - x1) // 2, abs(y2 - y1) // 2)

    # Four straight edges
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)

    # Four corner arcs
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)


def overlay_transparent_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    alpha: float = 0.6,
) -> None:
    """Draw a semi-transparent filled rectangle onto img (in-place)."""
    x1, y1 = pt1
    x2, y2 = pt2
    # Clamp to image bounds
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    sub = img[y1:y2, x1:x2]
    rect = np.full_like(sub, color, dtype=np.uint8)
    cv2.addWeighted(rect, alpha, sub, 1.0 - alpha, 0, sub)


# ═══════════════════════════════════════════════════════════════════════
# Trajectory Drawer
# ═══════════════════════════════════════════════════════════════════════

class TrajectoryDrawer:
    """Maintains per-track position history and draws movement trails."""

    def __init__(self, max_length: int = 30):
        self.max_length = max_length
        self._history: dict[int, list[tuple[int, int]]] = defaultdict(list)

    def update(self, track_id: int, cx: int, cy: int) -> None:
        """Record a new center position for a track."""
        trail = self._history[track_id]
        trail.append((cx, cy))
        if len(trail) > self.max_length:
            trail.pop(0)

    def draw(self, frame: np.ndarray) -> None:
        """Draw all trajectory trails onto the frame."""
        for track_id, trail in self._history.items():
            if len(trail) < 2:
                continue
            color = get_track_color(track_id)
            n = len(trail)
            for i in range(1, n):
                # Fade opacity from oldest to newest
                alpha = int(255 * (i / n))
                pt_color = (
                    int(color[0] * alpha / 255),
                    int(color[1] * alpha / 255),
                    int(color[2] * alpha / 255),
                )
                thickness = max(1, int(2 * (i / n) + 1))
                cv2.line(frame, trail[i - 1], trail[i], pt_color, thickness, cv2.LINE_AA)
            # Draw a small dot at the current position
            cv2.circle(frame, trail[-1], 4, color, -1, cv2.LINE_AA)

    def prune(self, active_ids: set[int]) -> None:
        """Remove trails for tracks that are no longer active."""
        stale = set(self._history.keys()) - active_ids
        for tid in stale:
            del self._history[tid]


# ═══════════════════════════════════════════════════════════════════════
# Visualizer
# ═══════════════════════════════════════════════════════════════════════

class Visualizer:
    """Professional detection visualization with stats overlay."""

    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE_LABEL = 0.50
    FONT_SCALE_STATS = 0.50
    FONT_THICKNESS = 1

    @staticmethod
    def draw_detection(
        frame: np.ndarray,
        bbox: list[float],
        track_id: int,
        confidence: float,
        speed: Optional[float] = None,
    ) -> None:
        """Draw a single detection with professional styling."""
        x1, y1, x2, y2 = [int(v) for v in bbox]
        color = get_track_color(track_id)

        # ── Rounded bounding box ──
        draw_rounded_rect(frame, (x1, y1), (x2, y2), color, thickness=2, radius=6)

        # ── Build label text ──
        label = f"{CLASS_NAME}  ID:{track_id}  {confidence * 100:.0f}%"
        if speed is not None and speed > 0.5:
            label += f"  {speed:.0f}px/s"

        (tw, th), baseline = cv2.getTextSize(
            label, Visualizer.FONT, Visualizer.FONT_SCALE_LABEL, Visualizer.FONT_THICKNESS
        )

        # ── Semi-transparent label background ──
        label_y1 = max(0, y1 - th - 10)
        label_y2 = y1
        label_x2 = x1 + tw + 10
        overlay_transparent_rect(frame, (x1, label_y1), (label_x2, label_y2), color, alpha=0.7)

        # ── Label text ──
        cv2.putText(
            frame, label,
            (x1 + 5, y1 - 4),
            Visualizer.FONT, Visualizer.FONT_SCALE_LABEL,
            (255, 255, 255), Visualizer.FONT_THICKNESS, cv2.LINE_AA,
        )

    @staticmethod
    def draw_stats_overlay(
        frame: np.ndarray,
        fps: float,
        num_objects: int,
        num_tracked: int,
        avg_conf: float,
        frame_num: int,
        inference_ms: float,
        gpu_mem_mb: Optional[float] = None,
    ) -> None:
        """Draw a live statistics panel in the top-left corner."""
        lines = [
            f"FPS : {fps:.1f}",
            f"Objects : {num_objects}",
            f"Tracked : {num_tracked}",
            f"Confidence : {avg_conf * 100:.1f}%",
            f"Frame : {frame_num}",
            f"Inference : {inference_ms:.1f}ms",
        ]
        if gpu_mem_mb is not None:
            lines.append(f"GPU Mem : {gpu_mem_mb:.0f}MB")

        line_h = 22
        pad = 10
        panel_w = 220
        panel_h = len(lines) * line_h + pad * 2

        overlay_transparent_rect(frame, (0, 0), (panel_w, panel_h), STATS_BG_COLOR, alpha=0.65)

        for i, line in enumerate(lines):
            y = pad + (i + 1) * line_h - 4
            cv2.putText(
                frame, line,
                (pad, y),
                Visualizer.FONT, Visualizer.FONT_SCALE_STATS,
                STATS_ACCENT_COLOR, 1, cv2.LINE_AA,
            )


# ═══════════════════════════════════════════════════════════════════════
# Output Manager
# ═══════════════════════════════════════════════════════════════════════

class OutputManager:
    """Manages timestamped output directory and all file generation."""

    def __init__(self, base_dir: str = "outputs"):
        ts = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        self.run_dir = os.path.join(base_dir, f"run_{ts}")
        os.makedirs(self.run_dir, exist_ok=True)

        self._log_path = os.path.join(self.run_dir, "execution_log.txt")
        self._log_file = open(self._log_path, "w", encoding="utf-8")
        self.log(f"=== Aerial Vision — Production Surveillance v{VERSION} ===")
        self.log(f"Run directory: {self.run_dir}")
        self.log(f"Timestamp: {datetime.now().isoformat()}")

    def log(self, msg: str) -> None:
        """Write a timestamped line to both stdout and execution_log.txt."""
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        self._log_file.write(line + "\n")
        self._log_file.flush()

    def path(self, filename: str) -> str:
        """Return the full path to a file inside the run directory."""
        return os.path.join(self.run_dir, filename)

    def save_json(self, records: list[dict], filename: str = "detections.json") -> None:
        """Save detection records as JSON."""
        fpath = self.path(filename)
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        self.log(f"Saved {filename} ({len(records)} records)")

    def save_csv(self, records: list[dict], filename: str = "detections.csv") -> None:
        """Save detection records as CSV."""
        if not records:
            self.log(f"No records to save for {filename}")
            return
        fpath = self.path(filename)
        fieldnames = ["Frame", "ID", "Confidence", "CenterX", "CenterY", "Width", "Height"]
        with open(fpath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in records:
                x1, y1, x2, y2 = r["bbox"]
                writer.writerow({
                    "Frame": r["frame"],
                    "ID": r["id"],
                    "Confidence": f"{r['confidence']:.4f}",
                    "CenterX": f"{(x1 + x2) / 2:.1f}",
                    "CenterY": f"{(y1 + y2) / 2:.1f}",
                    "Width": f"{x2 - x1:.1f}",
                    "Height": f"{y2 - y1:.1f}",
                })
        self.log(f"Saved {filename} ({len(records)} rows)")

    def save_statistics(self, stats: dict, filename: str = "statistics.json") -> None:
        """Save aggregate statistics as JSON."""
        fpath = self.path(filename)
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        self.log(f"Saved {filename}")

    def save_config(self, config: dict, filename: str = "config_used.json") -> None:
        """Save the exact configuration used for reproducibility."""
        fpath = self.path(filename)
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        self.log(f"Saved {filename}")

    def save_system_info(self, filename: str = "system_info.json") -> None:
        """Save system and environment information."""
        info: dict[str, Any] = {
            "python_version": sys.version,
            "platform": platform.platform(),
            "os": platform.system(),
            "machine": platform.machine(),
            "opencv_version": cv2.__version__,
        }
        try:
            import torch
            info["torch_version"] = torch.__version__
            info["cuda_available"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                info["cuda_version"] = torch.version.cuda
                info["gpu_name"] = torch.cuda.get_device_name(0)
                info["gpu_memory_total_mb"] = round(
                    torch.cuda.get_device_properties(0).total_mem / 1024**2
                )
        except ImportError:
            info["torch_version"] = "NOT FOUND"
        fpath = self.path(filename)
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        self.log(f"Saved {filename}")

    def save_runtime(self, stats: dict, filename: str = "runtime.txt") -> None:
        """Save human-readable runtime summary."""
        fpath = self.path(filename)
        with open(fpath, "w", encoding="utf-8") as f:
            for key, val in stats.items():
                f.write(f"{key:.<30s} {val}\n")
        self.log(f"Saved {filename}")

    def save_summary(self, stats: dict, config: dict, filename: str = "summary.md") -> None:
        """Generate a markdown summary report."""
        fpath = self.path(filename)
        with open(fpath, "w", encoding="utf-8") as f:
            f.write("# Aerial Vision — Production Run Summary\n\n")
            f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("## Configuration\n\n")
            f.write(f"| Parameter | Value |\n|-----------|-------|\n")
            for k, v in config.items():
                f.write(f"| {k} | `{v}` |\n")
            f.write("\n## Results\n\n")
            f.write(f"| Metric | Value |\n|--------|-------|\n")
            for k, v in stats.items():
                f.write(f"| {k} | {v} |\n")
            f.write(f"\n## Output Files\n\n")
            for fname in sorted(os.listdir(self.run_dir)):
                size = os.path.getsize(os.path.join(self.run_dir, fname))
                f.write(f"- `{fname}` ({size:,} bytes)\n")
        self.log(f"Saved {filename}")

    def close(self) -> None:
        """Close the log file."""
        self._log_file.close()


# ═══════════════════════════════════════════════════════════════════════
# Production Pipeline
# ═══════════════════════════════════════════════════════════════════════

class ProductionPipeline:
    """
    Main orchestrator: detect → track → kinematics → visualize → save.

    This class ties together the frozen Swin Transformer detector,
    DeepSORT tracker, and kinematics analyzer into a single pipeline
    that processes video, images, or webcam input.
    """

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.output = OutputManager(args.output)
        self.visualizer = Visualizer()
        self.trajectory = TrajectoryDrawer(max_length=args.trail_length)

        self._detector = None
        self._tracker = None
        self._kinematics = None
        self._tracker_available = False
        self._kinematics_available = False

        self._all_records: list[dict] = []
        self._latencies: list[float] = []
        self._confidences: list[float] = []

    # ── Initialization ────────────────────────────────────────────────

    def _init_detector(self) -> None:
        """Initialize the Swin Transformer detector via MMDetection."""
        self.output.log("Initializing detector...")
        self.output.log(f"  Weights : {self.args.weights}")
        self.output.log(f"  Config  : {self._resolve_config()}")
        self.output.log(f"  Device  : {self._resolve_device()}")

        t0 = time.time()
        try:
            import torch
            from mmdet.apis import init_detector
            config_path = self._resolve_config()
            device = self._resolve_device()
            self._detector = init_detector(config_path, self.args.weights, device=device)
            self._detector.eval()
            elapsed = time.time() - t0
            self.output.log(f"Detector ready in {elapsed:.1f}s")
        except Exception as e:
            self.output.log(f"FATAL: Failed to initialize detector: {e}")
            sys.exit(1)

    def _init_tracker(self) -> None:
        """Initialize DeepSORT tracker (graceful fallback if unavailable)."""
        if self.args.mode == "detect":
            self.output.log("Tracking disabled (--mode detect)")
            return
        try:
            from tracking.tracker import ObjectTracker
            self._tracker = ObjectTracker(max_age=15, n_init=3, min_frames=3)
            self._tracker_available = True
            self.output.log("DeepSORT tracker initialized")
        except ImportError as e:
            self.output.log(f"WARNING: Tracker unavailable ({e}). Running detection-only.")
            self._tracker_available = False

    def _init_kinematics(self) -> None:
        """Initialize kinematics analyzer (graceful fallback if unavailable)."""
        if self.args.mode == "detect":
            return
        try:
            from kinematics.analysis import KinematicsAnalyzer
            self._kinematics = KinematicsAnalyzer(fps=30)
            self._kinematics_available = True
            self.output.log("Kinematics analyzer initialized")
        except ImportError as e:
            self.output.log(f"WARNING: Kinematics unavailable ({e}). Speed estimation disabled.")
            self._kinematics_available = False

    def _resolve_config(self) -> str:
        """Resolve the model config path from --config or auto-detect."""
        if self.args.config:
            return self.args.config
        weight_dir = os.path.dirname(self.args.weights)
        candidates = list(Path(weight_dir).glob("*.py"))
        if not candidates:
            self.output.log(f"ERROR: No .py config found in {weight_dir}. Use --config.")
            sys.exit(1)
        return str(candidates[0])

    def _resolve_device(self) -> str:
        """Resolve compute device with automatic CUDA fallback."""
        if self.args.device:
            return self.args.device
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda:0"
        except ImportError:
            pass
        self.output.log("WARNING: CUDA not available. Falling back to CPU.")
        return "cpu"

    def _get_gpu_memory(self) -> Optional[float]:
        """Return current GPU memory usage in MB, or None."""
        try:
            import torch
            if torch.cuda.is_available():
                return torch.cuda.memory_allocated(0) / 1024**2
        except Exception:
            pass
        return None

    # ── Core inference ────────────────────────────────────────────────

    def _detect(self, frame: np.ndarray) -> list[dict]:
        """Run detection on a single BGR frame. Returns list of dicts."""
        from mmdet.apis import inference_detector
        import torch

        with torch.no_grad():
            result = inference_detector(self._detector, frame)

        pred = result.pred_instances
        boxes = pred.bboxes.cpu().numpy()
        scores = pred.scores.cpu().numpy()

        detections = []
        for box, score in zip(boxes, scores):
            if score < self.args.conf:
                continue
            detections.append({
                "bbox": box.tolist(),
                "score": float(score),
                "class_id": CLASS_ID,
                "label": CLASS_NAME,
            })
        return detections

    # ── Frame processing ──────────────────────────────────────────────

    def _process_frame(
        self, frame: np.ndarray, frame_idx: int, fps_val: float
    ) -> np.ndarray:
        """
        Full pipeline for one frame:
        detect → track → kinematics → visualize → record.
        Returns the annotated frame.
        """
        t0 = time.time()
        detections = self._detect(frame)
        inference_ms = (time.time() - t0) * 1000
        self._latencies.append(time.time() - t0)

        num_objects = len(detections)
        tracked_objects = []
        speed_map: dict[int, float] = {}

        # ── Tracking ──
        if self._tracker_available and self._tracker is not None:
            tracked_objects = self._tracker.update(detections, frame)

            # ── Kinematics ──
            if self._kinematics_available and self._kinematics is not None and tracked_objects:
                kin_results = self._kinematics.update(tracked_objects)
                speed_map = {k["track_id"]: k["speed"] for k in kin_results}

            # ── Update trajectories ──
            active_ids = set()
            for t in tracked_objects:
                tid = t["track_id"]
                bx1, by1, bx2, by2 = t["bbox"]
                cx = int((bx1 + bx2) / 2)
                cy = int((by1 + by2) / 2)
                self.trajectory.update(tid, cx, cy)
                active_ids.add(tid)
            self.trajectory.prune(active_ids)

        # ── Visualization ──
        # Draw trajectories first (behind boxes)
        self.trajectory.draw(frame)

        if tracked_objects:
            # Draw tracked objects with IDs
            for t in tracked_objects:
                self._confidences.append(t["score"])
                speed = speed_map.get(t["track_id"])
                self.visualizer.draw_detection(
                    frame, t["bbox"], t["track_id"], t["score"], speed
                )
                # Record for JSON/CSV
                self._all_records.append({
                    "frame": frame_idx,
                    "id": t["track_id"],
                    "class": CLASS_NAME,
                    "confidence": round(t["score"], 4),
                    "bbox": [int(v) for v in t["bbox"]],
                })
        else:
            # No tracker — draw raw detections with sequential IDs
            for i, det in enumerate(detections):
                self._confidences.append(det["score"])
                self.visualizer.draw_detection(
                    frame, det["bbox"], i, det["score"]
                )
                self._all_records.append({
                    "frame": frame_idx,
                    "id": i,
                    "class": CLASS_NAME,
                    "confidence": round(det["score"], 4),
                    "bbox": [int(v) for v in det["bbox"]],
                })

        # ── Stats overlay ──
        avg_conf = (
            sum(self._confidences[-50:]) / len(self._confidences[-50:])
            if self._confidences else 0.0
        )
        self.visualizer.draw_stats_overlay(
            frame,
            fps=fps_val,
            num_objects=num_objects,
            num_tracked=len(tracked_objects),
            avg_conf=avg_conf,
            frame_num=frame_idx,
            inference_ms=inference_ms,
            gpu_mem_mb=self._get_gpu_memory(),
        )

        return frame

    # ── Video processing ──────────────────────────────────────────────

    def _process_video(self, source: str) -> None:
        """Process a video file frame by frame."""
        self.output.log(f"Processing video: {source}")
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            self.output.log(f"ERROR: Cannot open video: {source}")
            sys.exit(1)

        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Update kinematics FPS
        if self._kinematics is not None:
            self._kinematics.fps = fps_in

        self.output.log(f"  Resolution : {width}x{height}")
        self.output.log(f"  FPS        : {fps_in:.1f}")
        self.output.log(f"  Frames     : {total_frames}")

        # Video writer
        out_path = self.output.path("annotated.mp4")
        writer = None
        if self.args.save_video:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, fps_in, (width, height))

        frame_idx = 0
        fps_counter_start = time.time()
        fps_val = 0.0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Calculate real-time FPS
            elapsed_since_start = time.time() - fps_counter_start
            fps_val = (frame_idx + 1) / max(elapsed_since_start, 1e-9)

            # Process frame
            annotated = self._process_frame(frame, frame_idx, fps_val)

            # Write output
            if writer is not None:
                writer.write(annotated)

            # Live preview
            if self.args.show:
                try:
                    cv2.imshow("Aerial Vision", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self.output.log("User requested quit via 'q' key")
                        break
                except Exception:
                    pass

            # Progress logging
            if frame_idx % 30 == 0 or frame_idx == total_frames - 1:
                pct = (frame_idx + 1) / max(total_frames, 1) * 100
                lat = self._latencies[-1] if self._latencies else 0
                self.output.log(
                    f"  Frame {frame_idx + 1}/{total_frames} ({pct:.0f}%) | "
                    f"FPS={fps_val:.1f} | lat={lat * 1000:.0f}ms | "
                    f"dets={len(self._all_records)}"
                )

            frame_idx += 1

        cap.release()
        if writer is not None:
            writer.release()
            self.output.log(f"Annotated video saved: {out_path}")

        if self.args.show:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    # ── Image processing ──────────────────────────────────────────────

    def _process_images(self, paths: list[str]) -> None:
        """Process a list of image files."""
        self.output.log(f"Processing {len(paths)} image(s)...")
        ann_dir = self.output.path("annotated_images")
        os.makedirs(ann_dir, exist_ok=True)

        for idx, img_path in enumerate(paths):
            frame = cv2.imread(img_path)
            if frame is None:
                self.output.log(f"  WARNING: Cannot read {img_path}")
                continue

            annotated = self._process_frame(frame, idx, fps_val=0.0)
            out_path = os.path.join(ann_dir, os.path.basename(img_path))
            cv2.imwrite(out_path, annotated)

            if (idx + 1) % 10 == 0 or idx == 0:
                self.output.log(f"  Image {idx + 1}/{len(paths)} | dets={len(self._all_records)}")

        self.output.log(f"Annotated images saved to: {ann_dir}")

    # ── Webcam processing ─────────────────────────────────────────────

    def _process_webcam(self) -> None:
        """Process live webcam feed."""
        self.output.log("Starting webcam capture (press 'q' to stop)...")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.output.log("ERROR: Cannot open webcam.")
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = None
        if self.args.save_video:
            out_path = self.output.path("annotated.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, 15.0, (width, height))

        frame_idx = 0
        t_start = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            fps_val = (frame_idx + 1) / max(time.time() - t_start, 1e-9)
            annotated = self._process_frame(frame, frame_idx, fps_val)

            if writer is not None:
                writer.write(annotated)

            try:
                cv2.imshow("Aerial Vision — Webcam", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            except Exception:
                break

            frame_idx += 1

        cap.release()
        if writer is not None:
            writer.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        self.output.log(f"Webcam session ended. {frame_idx} frames captured.")

    # ── Main entry ────────────────────────────────────────────────────

    def run(self) -> None:
        """Execute the full production pipeline."""
        t_total_start = time.time()

        # ── Validate inputs ──
        if not os.path.isfile(self.args.weights):
            self.output.log(f"ERROR: Checkpoint not found: {self.args.weights}")
            sys.exit(1)

        source = self.args.source
        is_webcam = source == "0" or source == "webcam"
        is_video = (
            not is_webcam
            and os.path.isfile(source)
            and Path(source).suffix.lower() in VIDEO_EXTENSIONS
        )
        is_dir = os.path.isdir(source)
        is_image = (
            not is_webcam
            and not is_dir
            and os.path.isfile(source)
            and Path(source).suffix.lower() in IMAGE_EXTENSIONS
        )

        if not is_webcam and not os.path.exists(source):
            self.output.log(f"ERROR: Input source not found: {source}")
            sys.exit(1)

        # ── Save config ──
        config_snapshot = {
            "source": source,
            "weights": self.args.weights,
            "config": self._resolve_config(),
            "mode": self.args.mode,
            "confidence_threshold": self.args.conf,
            "device": self._resolve_device(),
            "trail_length": self.args.trail_length,
            "save_json": self.args.save_json,
            "save_csv": self.args.save_csv,
            "save_video": self.args.save_video,
            "version": VERSION,
        }
        self.output.save_config(config_snapshot)
        self.output.save_system_info()

        # ── Initialize modules ──
        self._init_detector()
        self._init_tracker()
        self._init_kinematics()

        self.output.log("=" * 60)
        self.output.log("INFERENCE STARTING")
        self.output.log("=" * 60)

        # ── Process ──
        if is_webcam:
            self._process_webcam()
        elif is_video:
            self._process_video(source)
        elif is_dir:
            image_paths = sorted([
                os.path.join(source, f)
                for f in os.listdir(source)
                if Path(f).suffix.lower() in IMAGE_EXTENSIONS
            ])
            if not image_paths:
                self.output.log(f"ERROR: No images found in {source}")
                sys.exit(1)
            self._process_images(image_paths)
        elif is_image:
            self._process_images([source])
        else:
            self.output.log(f"ERROR: Unsupported source type: {source}")
            sys.exit(1)

        # ── Generate outputs ──
        total_time = time.time() - t_total_start
        avg_lat = sum(self._latencies) / max(len(self._latencies), 1)
        avg_fps = 1.0 / avg_lat if avg_lat > 0 else 0.0
        avg_conf = sum(self._confidences) / max(len(self._confidences), 1)

        stats = {
            "Source": source,
            "Mode": self.args.mode,
            "Frames Processed": len(self._latencies),
            "Total Detections": len(self._all_records),
            "Unique Track IDs": len(set(r["id"] for r in self._all_records)) if self._all_records else 0,
            "Average Confidence": f"{avg_conf:.4f}",
            "Average Latency": f"{avg_lat:.4f}s",
            "Average FPS": f"{avg_fps:.2f}",
            "Total Runtime": f"{total_time:.1f}s",
            "Detector": "Swin Transformer (Faster R-CNN)",
            "Checkpoint": os.path.basename(self.args.weights),
            "CUDA": self._resolve_device(),
            "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        try:
            import torch
            if torch.cuda.is_available():
                stats["GPU"] = torch.cuda.get_device_name(0)
        except Exception:
            pass

        if self.args.save_json:
            self.output.save_json(self._all_records)
        if self.args.save_csv:
            self.output.save_csv(self._all_records)

        self.output.save_statistics(stats)
        self.output.save_runtime(stats)
        self.output.save_summary(stats, config_snapshot)

        # ── Final report ──
        self.output.log("=" * 60)
        self.output.log("RUN COMPLETE")
        self.output.log("=" * 60)
        self.output.log(f"Frames      : {len(self._latencies)}")
        self.output.log(f"Detections  : {len(self._all_records)}")
        self.output.log(f"Tracks      : {len(set(r['id'] for r in self._all_records)) if self._all_records else 0}")
        self.output.log(f"Avg FPS     : {avg_fps:.2f}")
        self.output.log(f"Avg Latency : {avg_lat * 1000:.1f}ms")
        self.output.log(f"Avg Conf    : {avg_conf:.3f}")
        self.output.log(f"Runtime     : {total_time:.1f}s")
        self.output.log(f"Output dir  : {self.output.run_dir}")
        self.output.close()


# ═══════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════

def build_cli() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="production_detector",
        description=(
            "Aerial Vision — Production Surveillance System\n"
            "Single-class aerial object detection & tracking."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            '  python production_detector.py --source demo.mp4 --weights best.pth\n'
            '  python production_detector.py --source images/ --weights best.pth --mode detect\n'
            '  python production_detector.py --source 0 --weights best.pth --show\n'
        ),
    )

    parser.add_argument(
        "--source", required=True,
        help="Path to video, image, directory, or '0' for webcam",
    )
    parser.add_argument(
        "--weights", required=True,
        help="Path to .pth checkpoint file",
    )
    parser.add_argument(
        "--config", default=None,
        help="Path to MMDetection config .py (auto-detected from weights dir if omitted)",
    )
    parser.add_argument(
        "--output", default="outputs",
        help="Base output directory (default: outputs)",
    )
    parser.add_argument(
        "--mode", default="production", choices=["production", "detect"],
        help="'production' = detection + tracking + visualization. 'detect' = detection only.",
    )
    parser.add_argument(
        "--conf", type=float, default=0.5,
        help="Confidence threshold (default: 0.5)",
    )
    parser.add_argument(
        "--device", default=None,
        help="Compute device: 'cuda:0' or 'cpu' (default: auto)",
    )
    parser.add_argument(
        "--save-json", action="store_true", default=True,
        help="Save detections as JSON (default: True)",
    )
    parser.add_argument(
        "--no-save-json", dest="save_json", action="store_false",
        help="Disable JSON output",
    )
    parser.add_argument(
        "--save-csv", action="store_true", default=True,
        help="Save detections as CSV (default: True)",
    )
    parser.add_argument(
        "--no-save-csv", dest="save_csv", action="store_false",
        help="Disable CSV output",
    )
    parser.add_argument(
        "--save-video", action="store_true", default=True,
        help="Save annotated video (default: True)",
    )
    parser.add_argument(
        "--no-save-video", dest="save_video", action="store_false",
        help="Disable video output",
    )
    parser.add_argument(
        "--show", action="store_true", default=False,
        help="Show live preview window",
    )
    parser.add_argument(
        "--no-gui", action="store_true", default=False,
        help="Suppress all GUI windows",
    )
    parser.add_argument(
        "--trail-length", type=int, default=30,
        help="Trajectory trail length in frames (default: 30)",
    )

    return parser


# ═══════════════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════════════

def main() -> None:
    """Entry point for the production surveillance system."""
    parser = build_cli()
    args = parser.parse_args()

    # --no-gui overrides --show
    if args.no_gui:
        args.show = False

    pipeline = ProductionPipeline(args)
    pipeline.run()


if __name__ == "__main__":
    main()

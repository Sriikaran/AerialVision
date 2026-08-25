"""
run_video_swin.py
-----------------
Full pipeline: YouTube download → Swin Detection → DeepSORT Tracking → Output video.

Usage:
    python run_video_swin.py                    # uses default URL
    python run_video_swin.py --url <yt_url>     # custom YouTube URL
    python run_video_swin.py --no-display       # headless (no cv2.imshow)
"""

import argparse
import os
import subprocess
import sys
import time

import cv2

from detection.model import DetectionModel
from tracking.tracker import ObjectTracker

# =========================================================
# Constants / defaults
# =========================================================
DEFAULT_URL    = "https://www.youtube.com/watch?v=wZVbPe5HVvg"
INPUT_VIDEO    = "bird_drone_video.mp4"
OUTPUT_VIDEO   = "output_video.avi"
RESIZE_WIDTH   = 400          # process at this width for speed
MIN_FRAMES     = 5            # temporal gate — matches ObjectTracker default

# Visual palette
COLOR_AERIAL = (0, 255, 0)    # green

# =========================================================
# Step 1 — Download
# =========================================================
def download_video(url: str, output_path: str) -> None:
    if os.path.exists(output_path):
        print(f"[v] Video already cached: {output_path}")
        return

    # Remove any leftover partial files from a previous failed download
    stem = os.path.splitext(output_path)[0]
    for leftover in [f"{stem}.f137.mp4", f"{stem}.f140.m4a",
                     f"{stem}.f136.mp4", f"{stem}.f135.mp4"]:
        if os.path.exists(leftover):
            print(f"[*] Removing leftover partial file: {leftover}")
            os.remove(leftover)

    print(f"[>] Downloading: {url}")
    print("    (using single-stream mp4 -- no ffmpeg required)")
    try:
        subprocess.run(
            [
                "yt-dlp",
                # 'best[ext=mp4]' picks the best pre-merged mp4 stream.
                # No ffmpeg merging needed.
                "-f", "best[ext=mp4]/best",
                "--output", output_path,
                "--no-playlist",
                url,
            ],
            check=True,
        )
        if not os.path.exists(output_path):
            print(f"[!] yt-dlp finished but {output_path} not found.")
            sys.exit(1)
        print(f"[v] Saved to: {output_path}")
    except subprocess.CalledProcessError as exc:
        print(f"[x] yt-dlp failed: {exc}")
        sys.exit(1)
    except FileNotFoundError:
        print("[x] yt-dlp not found. Install with:  pip install yt-dlp")
        sys.exit(1)


# =========================================================
# Step 6 — Drawing helpers
# =========================================================
def draw_track(frame, track: dict) -> None:
    """Draw a single tracked object onto the frame (in-place)."""
    x1, y1, x2, y2 = map(int, track["bbox"])
    label_str = track.get("label", "Object")
    score     = track.get("score", 0.0)
    track_id  = track["track_id"]
    age       = track.get("age", 0)

    color = COLOR_AERIAL

    # Bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Label text
    text = f"{label_str} | ID: {track_id} | {score:.2f} [{age}f]"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

    # Label background pill
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, text, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                cv2.LINE_AA)


def draw_hud(frame, fps: float, n_dets: int, n_tracks: int) -> None:
    """Overlay HUD stats in the top-left corner."""
    lines = [
        f"FPS: {fps:5.1f}",
        f"Aerial Objects: {n_dets}",
        f"Active Tracks: {n_tracks}",
    ]
    y0 = 22
    for i, line in enumerate(lines):
        y = y0 + i * 22
        cv2.putText(frame, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


# =========================================================
# Main pipeline
# =========================================================
def run(url: str, display: bool) -> None:

    # -- Step 1: Download ---------------------------------------------------
    download_video(url, INPUT_VIDEO)

    # -- Step 3: Initialise models ------------------------------------------
    print("[*] Loading Swin DetectionModel...")
    detector = DetectionModel()          # auto GPU/CPU, loads Swin config+ckpt
    print(f"    device: {detector.device}")

    print("[*] Loading DeepSORT tracker...")
    tracker = ObjectTracker(min_frames=MIN_FRAMES)
    print(f"    min_frames: {tracker.min_frames}")

    # -- Step 2: Open video -------------------------------------------------
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        print(f"[x] Cannot open video: {INPUT_VIDEO}")
        sys.exit(1)

    src_w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Compute display / output resolution (maintain aspect ratio)
    scale  = RESIZE_WIDTH / src_w
    out_w  = RESIZE_WIDTH
    out_h  = int(src_h * scale)

    print(f"[*] Video: {src_w}×{src_h} @ {src_fps:.1f} fps  ({total} frames)")
    print(f"    Processing at: {out_w}×{out_h}")

    # -- Step 7: Prepare writer ---------------------------------------------
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, src_fps, (out_w, out_h))

    # -- Step 4–9: Frame loop -----------------------------------------------
    frame_idx  = 0
    fps_smooth = 0.0
    t_prev     = time.perf_counter()

    print(f"\n[>] Running pipeline. Press 'q' to stop.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[v] End of video.")
            break

        frame = cv2.resize(frame, (out_w, out_h))

        # Step 4a: Detect (filters 1-3 handled inside DetectionModel)
        detections = detector.predict(frame)

        # Step 4b–4c: Track (temporal gate handled inside ObjectTracker)
        tracks = tracker.update(detections, frame)

        # Step 6: Draw
        for t in tracks:
            draw_track(frame, t)

        # FPS calculation (exponential moving average)
        t_now      = time.perf_counter()
        inst_fps   = 1.0 / max(t_now - t_prev, 1e-6)
        fps_smooth = 0.9 * fps_smooth + 0.1 * inst_fps
        t_prev     = t_now

        draw_hud(frame, fps_smooth, len(detections), len(tracks))

        # Step 9: Console log every 30 frames
        if frame_idx % 30 == 0:
            print(f"  frame {frame_idx:05d} | FPS {fps_smooth:5.1f} | "
                  f"dets {len(detections):3d} | tracks {len(tracks):3d}")

        # Step 7: Write
        writer.write(frame)

        # Step 8: Display
        if display:
            cv2.imshow("Swin Tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[*] User quit.")
                break

        frame_idx += 1

    # -- Cleanup ------------------------------------------------------------
    cap.release()
    writer.release()
    if display:
        cv2.destroyAllWindows()

    print(f"\n[v] Output saved to: {OUTPUT_VIDEO}")
    print(f"    Processed {frame_idx} frames | Avg FPS: {fps_smooth:.1f}")


# =========================================================
# Entry point
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Swin + DeepSORT video pipeline")
    parser.add_argument("--url",        default=DEFAULT_URL,
                        help="YouTube URL to download")
    parser.add_argument("--no-display", action="store_true",
                        help="Disable live preview (headless mode)")
    args = parser.parse_args()

    run(url=args.url, display=not args.no_display)

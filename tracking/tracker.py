from collections import defaultdict

from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np

# =========================================================
# Constants
# =========================================================
_MIN_FRAMES = 5          # object must persist this many frames to be reported
_CLASS_LABELS = {0: "Aerial Object"}


class ObjectTracker:
    """
    DeepSORT tracker wired to the Swin DetectionModel output.

    Key additions over the old YOLO-based tracker:
      - Accepts the new DetectionModel dict format ("score" key instead of
        "confidence", plus the "label" field).
      - Temporal filter: tracks that have been confirmed for fewer than
        _MIN_FRAMES frames are silently dropped.  This removes short-lived
        false-Drone detections that survived the score / area / overlap
        post-processing in DetectionModel.

    Output schema (same fields as before + label + age):
        {
            "track_id": int,
            "bbox":     [x1, y1, x2, y2],
            "class_id": int,       # 0=Aerial Object
            "label":    str,       # "Aerial Object"
            "score":    float,
            "age":      int        # confirmed frames so far
        }
    """

    def __init__(self,
                 max_age: int = 10,
                 n_init: int = 3,
                 min_frames: int = _MIN_FRAMES):
        """
        Args:
            max_age:    Frames a track survives without a detection before deletion.
            n_init:     Detections required to confirm a new track (DeepSORT internal).
            min_frames: Minimum confirmed frames before a track is returned in output.
                        Acts as a second temporal gate on top of DeepSORT's n_init.
        """
        self.min_frames = min_frames

        # Per-track confirmed-frame counter (track_id -> count)
        self._age: dict[int, int] = defaultdict(int)

        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            nms_max_overlap=1.0,
            embedder="mobilenet",
            half=True,
            bgr=True,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, detections: list[dict], frame: np.ndarray) -> list[dict]:
        """
        Update tracker with detections from DetectionModel.predict().

        Args:
            detections: List of dicts produced by DetectionModel.predict():
                        [{"bbox": [x1,y1,x2,y2], "score": float,
                          "class_id": int, "label": str}, ...]
            frame:      BGR numpy image (same frame used for detection).

        Returns:
            List of stable tracked objects (persisted >= min_frames):
                [{"track_id": int, "bbox": [x1,y1,x2,y2],
                  "class_id": int, "label": str, "score": float,
                  "age": int}, ...]
        """
        # ---- Convert DetectionModel dicts to DeepSORT tuple format -----
        # DeepSORT expects: ([left, top, w, h], confidence, class_id)
        # DetectionModel outputs "score"; support legacy "confidence" too.
        ds_input = []
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            w   = x2 - x1
            h   = y2 - y1
            
            # Safety check to prevent DeepSORT crash on invalid boxes
            if w <= 0 or h <= 0:
                continue
                
            conf     = det.get("score", det.get("confidence", 0.0))
            class_id = det["class_id"]
            ds_input.append(([x1, y1, w, h], conf, class_id))

        # ---- Feed into DeepSORT ----------------------------------------
        tracks = self.tracker.update_tracks(ds_input, frame=frame)

        # ---- Collect confirmed tracks & apply temporal filter -----------
        active_ids: set[int] = set()
        tracked_objects: list[dict] = []

        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = int(track.track_id)
            active_ids.add(track_id)

            # Increment per-track age counter
            self._age[track_id] += 1

            # Temporal gate: drop objects that haven't persisted long enough
            if self._age[track_id] < self.min_frames:
                continue

            x1, y1, x2, y2 = track.to_ltrb()
            
            # Unconditionally set class to 0
            class_id = 0

            tracked_objects.append({
                "track_id": track_id,
                "bbox":     [x1, y1, x2, y2],
                "class_id": class_id,
                "label":    _CLASS_LABELS.get(class_id, "Unknown"),
                "score":    float(track.det_conf) if track.det_conf is not None else 0.0,
                "age":      self._age[track_id],
            })

        # ---- Prune age counters for tracks that no longer exist --------
        stale_ids = set(self._age.keys()) - active_ids
        for tid in stale_ids:
            del self._age[tid]

        return tracked_objects

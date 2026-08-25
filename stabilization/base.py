"""
Abstract base class for all stabilization strategies.

Every strategy must implement:
  - process_tracks(raw_tracks, frame_idx) -> list[dict]
  - reset(track_id) -> None
  - get_benchmark() -> dict
"""

from abc import ABC, abstractmethod


class StabilizationStrategy(ABC):
    """
    Strategy interface for temporal stabilization.

    Concrete implementations must not modify the raw_tracks list in-place.
    They must return a new list of track dicts with stabilized values.

    Track dict output schema (all strategies must produce this):
    {
        # === Original fields (preserved from tracker) ===
        "track_id":                 int,
        "raw_bbox":                 [x1, y1, x2, y2],   # original DeepSORT bbox
        "raw_score":                float,               # original detection confidence
        "label":                    str,
        "class_id":                 int,
        "age":                      int,

        # === Stabilized visualization fields ===
        "bbox":                     [x1, y1, x2, y2],   # smoothed bbox for rendering
        "score":                    float,               # smoothed confidence for display

        # === Diagnostic fields ===
        "velocity":                 [vx, vy],            # estimated center pixel/frame
        "kalman_prediction":        [x1,y1,x2,y2] | None,
        "stabilization_confidence": float,               # 0.0=unstable, 1.0=stable
        "stabilization_strategy":   str,                 # strategy name
        "is_ghost":                 bool,                # True = no detection this frame
    }
    """

    @abstractmethod
    def process_tracks(
        self,
        raw_tracks: list[dict],
        frame_idx: int,
    ) -> list[dict]:
        """
        Process a list of raw tracker outputs and return stabilized track dicts.

        Args:
            raw_tracks: List of dicts from ObjectTracker.update()
            frame_idx:  Current frame index (0-based)

        Returns:
            List of stabilized track dicts (see schema above)
        """
        ...

    @abstractmethod
    def reset(self, track_id: int) -> None:
        """Force-reset state for a given track_id (called on auto-reset trigger)."""
        ...

    @abstractmethod
    def get_benchmark(self) -> dict:
        """
        Return accumulated benchmark statistics.

        Returns:
            {
                "strategy":          str,
                "total_frames":      int,
                "avg_latency_us":    float,   # microseconds per frame
                "max_latency_us":    float,
                "ghost_frames":      int,
                "resets":            int,
            }
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this strategy (e.g. 'no_smoothing', 'ema', 'kalman_ema', 'one_euro')."""
        ...

"""
TemporalStabilizer context class.

Wraps any StabilizationStrategy and exposes a clean .update() API
to the inference pipeline. When ENABLE_TEMPORAL_STABILIZATION is False,
NoSmoothing is used automatically (zero overhead, same output schema).
"""

from stabilization.base import StabilizationStrategy
from stabilization.no_smoothing import NoSmoothing


class TemporalStabilizer:
    """
    Context class for the stabilization strategy pattern.

    Usage:
        stabilizer = TemporalStabilizer(strategy, enabled=True)
        stable_tracks = stabilizer.update(raw_tracks, frame_idx)
        metrics = stabilizer.get_benchmark()
    """

    def __init__(self, strategy: StabilizationStrategy, enabled: bool = True):
        """
        Args:
            strategy: Concrete StabilizationStrategy instance.
            enabled:  If False, bypasses all stabilization (uses NoSmoothing).
        """
        self._enabled  = enabled
        self._strategy = strategy if enabled else NoSmoothing()

    def update(self, raw_tracks: list[dict], frame_idx: int) -> list[dict]:
        """
        Stabilize a list of tracker outputs.

        Args:
            raw_tracks: List of dicts from ObjectTracker.update()
            frame_idx:  Current frame index

        Returns:
            List of stabilized track dicts with enriched schema.
        """
        if not raw_tracks:
            # Still call process_tracks to handle ghost frame emission
            return self._strategy.process_tracks([], frame_idx)
        return self._strategy.process_tracks(raw_tracks, frame_idx)

    def get_benchmark(self) -> dict:
        """Return accumulated benchmark statistics from the active strategy."""
        return self._strategy.get_benchmark()

    @property
    def strategy_name(self) -> str:
        return self._strategy.name

    @property
    def enabled(self) -> bool:
        return self._enabled

    def __repr__(self) -> str:
        return f"TemporalStabilizer(strategy={self._strategy.name}, enabled={self._enabled})"

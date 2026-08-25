"""
Temporal Stabilization Package for AerialVision Pipeline.

Usage:
    from stabilization.factory import build_stabilizer
    stabilizer = build_stabilizer("stabilization/temporal_stabilization.yaml")
    stable_tracks = stabilizer.update(raw_tracks, frame_idx)
"""

from stabilization.context import TemporalStabilizer
from stabilization.factory import build_stabilizer

__all__ = ["TemporalStabilizer", "build_stabilizer"]

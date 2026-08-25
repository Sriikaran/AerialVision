"""
TrackState and RenderState dataclasses.

Enforces an explicit boundary between tracker output (immutable truth)
and stabilizer output (display values). The renderer only ever reads RenderState.

Converter utility:
    track_dict_to_state(d, frame_idx) -> TrackState
"""

from __future__ import annotations
from dataclasses import dataclass, field


@dataclass(frozen=True)
class TrackState:
    """
    Immutable snapshot of what the tracker output for one object in one frame.

    This is the canonical "ground truth" of the tracking system.
    The stabilizer must never mutate this; it can only read from it.
    """
    track_id:  int
    bbox:      tuple[float, float, float, float]   # x1, y1, x2, y2 (raw DeepSORT)
    score:     float                               # raw detection confidence
    label:     str
    class_id:  int
    age:       int                                 # confirmed frames
    frame_idx: int                                 # which frame this came from

    @property
    def cx(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2.0

    @property
    def cy(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2.0

    @property
    def w(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def h(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> float:
        return self.w * self.h


@dataclass
class RenderState:
    """
    What gets drawn on screen for one object in one frame.

    Produced by the Temporal Stabilizer from a TrackState.
    All values here are for display only — do not use for detection or tracking logic.
    """
    track_id:                 int
    bbox:                     tuple[float, float, float, float]  # stabilized x1,y1,x2,y2
    score:                    float                              # smoothed display confidence
    label:                    str
    is_ghost:                 bool                               # no detection this frame
    velocity:                 tuple[float, float]               # estimated (vx, vy) px/frame
    kalman_prediction:        tuple[float, float, float, float] | None
    stabilization_confidence: float                              # 0=unstable, 1=stable
    strategy:                 str                               # which strategy produced this

    # Back-reference to the original tracker output (None for pure ghost frames)
    raw: TrackState | None = None

    @property
    def cx(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2.0

    @property
    def cy(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2.0

    @property
    def w(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def h(self) -> float:
        return self.bbox[3] - self.bbox[1]

    def to_dict(self) -> dict:
        """Convert to legacy dict format for backward compatibility with renderer."""
        raw_bbox = list(self.raw.bbox) if self.raw else list(self.bbox)
        raw_score = self.raw.score if self.raw else self.score
        return {
            "track_id":                  self.track_id,
            "bbox":                      list(self.bbox),
            "score":                     self.score,
            "label":                     self.label,
            "class_id":                  self.raw.class_id if self.raw else 0,
            "age":                       self.raw.age if self.raw else 0,
            "is_ghost":                  self.is_ghost,
            "velocity":                  list(self.velocity),
            "kalman_prediction":         list(self.kalman_prediction) if self.kalman_prediction else None,
            "stabilization_confidence":  self.stabilization_confidence,
            "stabilization_strategy":    self.strategy,
            "raw_bbox":                  raw_bbox,
            "raw_score":                 raw_score,
        }


def track_dict_to_state(d: dict, frame_idx: int) -> TrackState:
    """
    Convert a raw tracker output dict to a TrackState.

    Handles both the new schema (with 'score') and legacy ('confidence').
    """
    bbox = d.get("bbox", [0.0, 0.0, 1.0, 1.0])
    return TrackState(
        track_id  = int(d["track_id"]),
        bbox      = tuple(float(v) for v in bbox),  # type: ignore[arg-type]
        score     = float(d.get("score", d.get("confidence", 0.0))),
        label     = str(d.get("label", "Aerial Object")),
        class_id  = int(d.get("class_id", 0)),
        age       = int(d.get("age", 1)),
        frame_idx = frame_idx,
    )

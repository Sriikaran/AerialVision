"""
LearnedStabilizer — Extension point for future AI-based track smoothing.

The stabilization framework's Strategy Pattern makes it trivially easy
to add a learned smoother later without touching any other component.

Architectural candidates for future implementation:
    1. GRU (online-capable): 1-layer GRU per track, input = last N RenderStates,
       output = next stabilized bbox. Can run in real-time.

    2. Temporal Transformer (offline): Attends over a window of past+future frames.
       Higher quality but requires fixed-size context window.

    3. Kalman-Net: Data-driven estimation of process (Q) and measurement (R) noise
       matrices using a learned deep network. Preserves the Kalman structure while
       adapting noise parameters to the data distribution.

Training signal:
    Minimize:  w1 * jerk_loss + w2 * smoothness_loss - w3 * iou_with_future_gt
    Where gt = future raw detections (weak supervision from the detector itself)

The StabilizationStrategy ABC guarantees this will be a drop-in replacement.
"""

from stabilization.base import StabilizationStrategy


class LearnedStabilizer(StabilizationStrategy):
    """
    Future: GRU/Transformer-based learned track smoother.

    NOT IMPLEMENTED — This is an architectural extension point.
    The ABC ensures it will be a drop-in replacement for any existing strategy.

    To implement:
        1. Load a pretrained model (PyTorch/ONNX) in __init__
        2. Maintain a per-track ring buffer of last N RenderStates
        3. In process_tracks(), run the model on each track's ring buffer
        4. Return stabilized RenderState list (same schema as other strategies)

    Args:
        config: dict with at minimum:
            LEARNED_MODEL_PATH: str   — path to .pth or .onnx file
            LEARNED_WINDOW_SIZE: int  — context window length (default: 16)
            LEARNED_DEVICE: str       — 'cpu' or 'cuda:0'
    """

    def __init__(self, config: dict):
        raise NotImplementedError(
            "LearnedStabilizer is not yet implemented. "
            "This stub exists as an architectural extension point. "
            "See the module docstring for implementation guidance."
        )

    @property
    def name(self) -> str:
        return "learned"

    def process_tracks(self, raw_tracks: list[dict], frame_idx: int) -> list[dict]:
        raise NotImplementedError

    def reset(self, track_id: int) -> None:
        raise NotImplementedError

    def get_benchmark(self) -> dict:
        raise NotImplementedError

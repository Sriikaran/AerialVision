import os
import torch
import numpy as np
from torchvision.ops import box_iou
from mmengine.config import Config
from mmdet.apis import init_detector, inference_detector

# =========================================================
# Configuration
# =========================================================
_CONFIG    = os.path.join(os.path.dirname(__file__),
                          "..", "configs", "custom_faster_rcnn_swin.py")
_CKPT      = os.path.join(os.path.dirname(__file__),
                          "..", "work_dirs",
                          "custom_faster_rcnn_swin", "epoch_12.pth")

# Unified confidence threshold for generic aerial objects
_SCORE_THR = 0.5

_CLASS_LABELS = {0: "Aerial Object"}


class DetectionModel:
    """
    Faster R-CNN + Swin-T generic aerial object detection model.

    Replaces the YOLO-based DetectionModel; drop-in compatible with tracker.py.

    Post-processing pipeline (applied to every frame):
        1. Unified score threshold (Aerial Object > 0.5)
    """

    def __init__(self,
                 config_path: str = _CONFIG,
                 checkpoint_path: str = _CKPT,
                 device: str | None = None):
        """
        Args:
            config_path:     Path to the MMDetection config file.
            checkpoint_path: Path to the trained .pth checkpoint.
            device:          'cuda:0', 'cpu', or None (auto-detect).
        """
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device

        config_path     = os.path.normpath(config_path)
        checkpoint_path = os.path.normpath(checkpoint_path)

        cfg = Config.fromfile(config_path)
        self.model = init_detector(cfg, checkpoint_path, device=self.device)
        self.model.eval()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, frame: np.ndarray) -> list[dict]:
        """
        Run inference on a single OpenCV BGR frame.

        Args:
            frame: numpy array, shape (H, W, 3), uint8, BGR colour order.

        Returns:
            List of dicts, each containing:
                {
                    "bbox":     [x1, y1, x2, y2],   # float pixel coords
                    "score":    float,               # confidence [0, 1]
                    "class_id": int,                 # 0=Aerial Object
                    "label":    "Aerial Object"
                }
        """
        with torch.no_grad():
            result = inference_detector(self.model, frame)

        pred       = result.pred_instances
        raw_boxes  = pred.bboxes.cpu()    # (N, 4)
        raw_scores = pred.scores.cpu()    # (N,)
        raw_labels = pred.labels.cpu()    # (N,)  0=Bird, 1=Drone

        # ----- Filter 1: Unified score threshold ---------------
        score_keep = raw_scores > _SCORE_THR
        raw_boxes  = raw_boxes[score_keep]
        raw_scores = raw_scores[score_keep]
        raw_labels = raw_labels[score_keep]

        # ----- Build output list --------------------------------------
        detections = []
        for box, score, label in zip(raw_boxes, raw_scores, raw_labels):
            # Override any predicted class to generic 0
            class_id = 0
            detections.append({
                "bbox":     box.tolist(),          # [x1, y1, x2, y2]
                "score":    float(score),
                "class_id": class_id,
                "label":    _CLASS_LABELS.get(class_id, "Unknown"),
            })

        return detections

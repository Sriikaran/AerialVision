import os
import torch
import numpy as np
from PIL import Image
import cv2

# Safe import logic in case SAHI or WBF isn't used
try:
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction, get_prediction
    from sahi.prediction import ObjectPrediction
except ImportError:
    pass

try:
    from ensemble_boxes import nms, soft_nms, weighted_boxes_fusion
except ImportError:
    pass

from mmdet.apis import init_detector, inference_detector

class AdvancedInferenceEngine:
    def __init__(self, config):
        self.cfg = config
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        
        # Initialize standard MMDetection model
        self.model = init_detector(
            self.cfg["model_config"],
            self.cfg["checkpoint"],
            device=self.device
        )
        
        # Initialize SAHI wrapper if SAHI is requested
        self.sahi_model = None
        if self.cfg.get("use_sahi", False) or self.cfg.get("merge_strategy") in ["soft-nms-linear", "soft-nms-gaussian", "wbf"]:
            # Hack for SAHI with MMDetection 3.x where it looks for model.model.dataset_meta
            if not hasattr(self.model, 'model'):
                self.model.model = self.model
            
            self.sahi_model = AutoDetectionModel.from_pretrained(
                model_type='mmdet',
                model=self.model,
                config_path=self.cfg["model_config"],
                confidence_threshold=self.cfg["confidence_threshold"],
                image_size=1333,
                device=self.device,
            )
            
            import types
            def custom_perform_inference(self, image: np.ndarray):
                if isinstance(image, np.ndarray):
                    image = image[:, :, ::-1] # BGR conversion
                from mmdet.apis import inference_detector
                res = inference_detector(self.model, image)
                bboxes = res.pred_instances.bboxes.cpu().numpy().tolist()
                scores = res.pred_instances.scores.cpu().numpy().tolist()
                labels = res.pred_instances.labels.cpu().numpy().tolist()
                self._original_predictions = [{"bboxes": bboxes, "scores": scores, "labels": labels}]
            self.sahi_model.perform_inference = types.MethodType(custom_perform_inference, self.sahi_model)

    def _unify_to_aerial_object(self, sahi_prediction_list):
        """Force all detected classes to 0 ('Aerial Object')."""
        from sahi.annotation import Category
        for pred in sahi_prediction_list:
            pred.category = Category(id=0, name="Aerial Object")
        return sahi_prediction_list

    def predict_image(self, image_path):
        """Main prediction entry point, handles Auto-Zoom, SAHI, TTA, etc."""
        image = Image.open(image_path).convert("RGB")
        
        if self.cfg.get("use_auto_zoom", False):
            return self._predict_auto_zoom(image)
        else:
            return self._predict_standard(image)

    def _predict_standard(self, image):
        # We use SAHI wrapper even for standard inference if we need its advanced NMS
        if self.cfg.get("use_sahi", False):
            result = get_sliced_prediction(
                image,
                self.sahi_model,
                slice_height=self.cfg["slice_size"],
                slice_width=self.cfg["slice_size"],
                overlap_height_ratio=self.cfg["overlap_ratio"],
                overlap_width_ratio=self.cfg["overlap_ratio"],
                perform_standard_pred=True, # also predict on full image
                postprocess_type="NMM", # NMM=NMS/Soft-NMS
                postprocess_match_metric="IOU",
                postprocess_match_threshold=self.cfg["nms_iou_threshold"],
            )
            object_prediction_list = result.object_prediction_list
        else:
            # Full image prediction without SAHI but wrapping through SAHI for unified format
            if self.sahi_model is None:
                if not hasattr(self.model, 'model'):
                    self.model.model = self.model
                self.sahi_model = AutoDetectionModel.from_pretrained(
                    model_type='mmdet',
                    model=self.model,
                    config_path=self.cfg["model_config"],
                    confidence_threshold=self.cfg["confidence_threshold"],
                    image_size=1333,
                    device=self.device,
                )
                import types
                def custom_perform_inference(self, image: np.ndarray):
                    if isinstance(image, np.ndarray):
                        image = image[:, :, ::-1] # BGR conversion
                    from mmdet.apis import inference_detector
                    res = inference_detector(self.model, image)
                    bboxes = res.pred_instances.bboxes.cpu().numpy().tolist()
                    scores = res.pred_instances.scores.cpu().numpy().tolist()
                    labels = res.pred_instances.labels.cpu().numpy().tolist()
                    self._original_predictions = [{"bboxes": bboxes, "scores": scores, "labels": labels}]
                self.sahi_model.perform_inference = types.MethodType(custom_perform_inference, self.sahi_model)
            result = get_prediction(image, self.sahi_model)
            object_prediction_list = result.object_prediction_list

        object_prediction_list = self._unify_to_aerial_object(object_prediction_list)
        return self._apply_custom_nms(object_prediction_list)

    def _apply_custom_nms(self, predictions):
        """Apply Soft-NMS or WBF if configured."""
        merge_strategy = self.cfg.get("merge_strategy", "nms")
        if merge_strategy == "nms" or not predictions:
            return predictions
            
        boxes = []
        scores = []
        labels = []
        
        # Normalization is required for ensemble_boxes
        # Assuming maximum coordinate sizes can be grabbed from predictions roughly, but better to scale to 0-1
        max_x = max([p.bbox.maxx for p in predictions] + [1])
        max_y = max([p.bbox.maxy for p in predictions] + [1])
        # A rough normalization for soft_nms (it expects coords in [0, 1])
        for p in predictions:
            boxes.append([p.bbox.minx / max_x, p.bbox.miny / max_y, p.bbox.maxx / max_x, p.bbox.maxy / max_y])
            scores.append(p.score.value)
            labels.append(p.category.id)
            
        boxes = np.array(boxes)
        scores = np.array(scores)
        labels = np.array(labels)
        
        if merge_strategy == "soft-nms-linear":
            boxes, scores, labels = soft_nms([boxes], [scores], [labels], iou_thr=self.cfg["nms_iou_threshold"], method=1)
        elif merge_strategy == "soft-nms-gaussian":
            boxes, scores, labels = soft_nms([boxes], [scores], [labels], iou_thr=self.cfg["nms_iou_threshold"], method=2)
        elif merge_strategy == "wbf":
            boxes, scores, labels = weighted_boxes_fusion([boxes], [scores], [labels], iou_thr=self.cfg["nms_iou_threshold"])

        new_predictions = []
        for i in range(len(boxes)):
            if scores[i] >= self.cfg["confidence_threshold"]:
                pred = ObjectPrediction(
                    bbox=[boxes[i][0] * max_x, boxes[i][1] * max_y, boxes[i][2] * max_x, boxes[i][3] * max_y],
                    category_id=int(labels[i]),
                    category_name="Aerial Object",
                    score=float(scores[i])
                )
                new_predictions.append(pred)
        return new_predictions

    def _predict_auto_zoom(self, image):
        """Two-stage inference: full image -> crop around detections -> re-infer."""
        # 1. Full image inference
        base_predictions = self._predict_standard(image)
        
        refined_predictions = []
        img_w, img_h = image.size
        pad = self.cfg.get("auto_zoom_padding", 200)
        
        for pred in base_predictions:
            # Crop a region
            x1, y1, x2, y2 = pred.bbox.minx, pred.bbox.miny, pred.bbox.maxx, pred.bbox.maxy
            
            # Add padding
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            crop_x1 = max(0, cx - pad)
            crop_y1 = max(0, cy - pad)
            crop_x2 = min(img_w, cx + pad)
            crop_y2 = min(img_h, cy + pad)
            
            crop_img = image.crop((crop_x1, crop_y1, crop_x2, crop_y2))
            
            # 2. Re-infer on crop
            crop_preds = self._predict_standard(crop_img)
            
            best_crop_pred = None
            best_score = -1
            for cp in crop_preds:
                # Map coordinates back to full image
                cp_x1 = cp.bbox.minx + crop_x1
                cp_y1 = cp.bbox.miny + crop_y1
                cp_x2 = cp.bbox.maxx + crop_x1
                cp_y2 = cp.bbox.maxy + crop_y1
                
                # Check if it roughly overlaps with original detection
                # Simplistic check: center of new bounding box is inside the original bounding box 
                # (plus some margin)
                c_cx, c_cy = (cp_x1 + cp_x2) / 2, (cp_y1 + cp_y2) / 2
                margin = 50
                if (x1 - margin <= c_cx <= x2 + margin) and (y1 - margin <= c_cy <= y2 + margin):
                    if cp.score.value > best_score:
                        best_score = cp.score.value
                        # Reconstruct cp since bbox is frozen
                        best_crop_pred = ObjectPrediction(
                            bbox=[cp_x1, cp_y1, cp_x2, cp_y2],
                            category_id=cp.category.id,
                            category_name=cp.category.name,
                            score=cp.score.value
                        )

            if best_crop_pred and best_crop_pred.score.value > pred.score.value:
                refined_predictions.append(best_crop_pred)
            else:
                refined_predictions.append(pred)
                
        # Final NMS just in case crops produce overlapping boxes
        return self._apply_custom_nms(refined_predictions)

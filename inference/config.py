import os

# Inference Configuration
CONFIG = {
    # Dataset & Weights
    "model_config": "configs/custom_faster_rcnn_swin.py",
    "checkpoint": "work_dirs/master_dataset_baseline/best_coco_bbox_mAP_epoch_12.pth",
    "test_json": "data/master_dataset/test.json",
    
    # Base NMS Configuration
    "nms_iou_threshold": 0.5,
    "confidence_threshold": 0.05,
    
    # Output Control
    "output_dir": "benchmarks/",
    
    # SAHI Configuration
    "use_sahi": False,
    "slice_size": 512,
    "overlap_ratio": 0.2,
    
    # TTA Configuration
    "use_tta": False,
    
    # NMS Options: "nms", "soft-nms-linear", "soft-nms-gaussian", "wbf"
    "merge_strategy": "nms",
    
    # Auto-Zoom Refinement
    "use_auto_zoom": False,
    "auto_zoom_padding": 200,  # Expand bounding box by X pixels before cropping
}

def get_experiment_name(cfg):
    """Generate a consistent name based on current settings."""
    parts = ["baseline"]
    if cfg["use_sahi"]:
        parts.append("sahi")
    if "soft-nms" in cfg["merge_strategy"]:
        parts.append("softnms")
    elif cfg["merge_strategy"] == "wbf":
        parts.append("wbf")
    if cfg["use_tta"]:
        parts.append("tta")
    if cfg["use_auto_zoom"]:
        parts.append("autozoom")
    
    return "_".join(parts) if len(parts) > 1 else "baseline"

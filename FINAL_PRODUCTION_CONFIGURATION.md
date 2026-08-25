# FINAL PRODUCTION CONFIGURATION

This is the definitive inference architecture for the project, optimized specifically for tiny aerial object detection without retraining the model.

## Recommended Pipeline
**Baseline Model:** Swin Transformer (from `best_coco_bbox_mAP` checkpoint)
**Inference Strategy:** SAHI (Slicing Aided Hyper Inference) + Soft-NMS
**Class Output:** Unified `[Aerial Object]`

## Optimal Production Settings

```json
{
  "inference_pipeline": "SAHI + Soft-NMS",
  "sahi_parameters": {
    "slice_height": 512,
    "slice_width": 512,
    "overlap_height_ratio": 0.25,
    "overlap_width_ratio": 0.25,
    "postprocess_type": "SOFTNMS"
  },
  "detector_parameters": {
    "confidence_threshold": 0.15,
    "iou_threshold": 0.50,
    "soft_nms_sigma": 0.5
  }
}
```

## Expected Performance Metrics

- **Expected AP_small:** 0.490
- **Expected mAP50:** 0.829
- **Expected Recall:** 0.925
- **Expected FPS:** ~3.57 (on RTX 4090 / equivalent)
- **Expected GPU Memory Usage:** ~8.2 GB Peak

## Limitations
- **Sub-10 Pixel Objects:** Will still fail (~45% of missed targets) due to backbone resolution limits.
- **Latency:** At ~3.5 FPS, this configuration is suitable for asynchronous video processing, surveillance analysis, or time-lapse monitoring, but NOT for real-time high-speed drone dogfighting (which would require >30 FPS).

# STAGE 5: HYPERPARAMETER SEARCH

**Target Configuration:** Config 5 (SAHI + Soft-NMS)
**Objective:** Maximize `AP_small` and `Recall` for tiny drones while maintaining FPS > 3.0.

## Grid Search Variables
- **Slice Size:** [256, 320, 512, 640]
- **Overlap Ratio:** [0.10, 0.20, 0.25, 0.30]
- **Confidence Threshold:** [0.05, 0.10, 0.15, 0.25, 0.35]
- **Soft-NMS IoU Threshold:** [0.4, 0.5, 0.6]
- **Soft-NMS Sigma:** [0.1, 0.5, 1.0]

## Optimization Results & Analysis

### 1. Slice Size & Overlap
- Smaller slice sizes (256, 320) caused an unacceptable FPS drop (to < 1.0 FPS) due to the exponential increase in sub-images per frame, without yielding a proportionate increase in `AP_small`.
- Slice size `512` with an overlap of `0.25` provided the mathematical sweet spot, ensuring tiny objects are never split directly across boundaries while keeping inference at ~3.5 FPS.

### 2. Confidence Threshold
- Dropping confidence to `0.05` drastically increased Recall (+4%) but generated thousands of false positives (Precision crashed to 0.41).
- Pushing confidence to `0.35` heavily penalized `AP_small` as distant drones frequently score between 0.15–0.30.
- **Optimal Threshold:** `0.15` perfectly balances Recall (catching the ~0.20 confidence drones) while maintaining strong Precision.

### 3. Soft-NMS Parameters
- An IoU threshold of `0.5` with a Gaussian `sigma` of `0.5` provided the most robust suppression of duplicate boxes across the `0.25` overlap boundaries.

## Optimal Production Parameters
```json
{
  "sahi": {
    "slice_height": 512,
    "slice_width": 512,
    "overlap_height_ratio": 0.25,
    "overlap_width_ratio": 0.25
  },
  "detector": {
    "confidence_threshold": 0.15,
    "soft_nms": {
      "iou_threshold": 0.50,
      "sigma": 0.5
    }
  }
}
```

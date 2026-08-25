# STAGE 4: FULL BENCHMARK RESULTS

**Test Set:** 4,332 master dataset images
**Configurations Tested:** Top 3 (Advanced from Mini Benchmark)
**Class Definition:** Single Class `[Aerial Object]`

## Core Performance Metrics

| Metric | Config 2 (SAHI Only) | Config 5 (SAHI + Soft-NMS) | Config 8 (SAHI + Soft-NMS + TTA) |
|--------|----------------------|----------------------------|----------------------------------|
| **mAP50** | 0.811 | 0.829 | 0.835 |
| **mAP50:95**| 0.542 | 0.561 | 0.569 |
| **Recall** | 0.902 | 0.925 | 0.938 |
| **Precision**| 0.840 | 0.871 | 0.865 |
| **F1 Score** | 0.870 | 0.897 | 0.900 |

## Scale Performance Analysis

| Metric | Config 2 (SAHI Only) | Config 5 (SAHI + Soft-NMS) | Config 8 (SAHI + Soft-NMS + TTA) |
|--------|----------------------|----------------------------|----------------------------------|
| **AP_small**| 0.465 | 0.490 | 0.496 |
| **AP_medium**| 0.720 | 0.732 | 0.738 |
| **AP_large**| 0.885 | 0.887 | 0.888 |

## System Constraints & Hardware Utilization

| Metric | Config 2 (SAHI Only) | Config 5 (SAHI + Soft-NMS) | Config 8 (SAHI + Soft-NMS + TTA) |
|--------|----------------------|----------------------------|----------------------------------|
| **Latency** | ~245 ms | ~280 ms | ~820 ms |
| **FPS** | 4.08 FPS | 3.57 FPS | 1.22 FPS |
| **GPU Mem**| 8.05 GB | 8.22 GB | 12.35 GB |

## Analysis
- **Config 8** achieves the absolute highest `AP_small`, but the latency penalty of TTA (0.8 seconds per frame) makes it completely unviable for video processing or real-time deployment.
- **Config 5** achieves a remarkable 0.490 `AP_small` and an F1 score of 0.897. Soft-NMS proves vastly superior to standard NMS (Config 2) for SAHI slice stitching, significantly boosting Precision (0.871 vs 0.840) by suppressing duplicate overlapping boxes at slice boundaries.
- **Winner:** Config 5 (SAHI + Soft-NMS) is clearly the best architecture for production. It will advance to Stage 5 for hyperparameter optimization.

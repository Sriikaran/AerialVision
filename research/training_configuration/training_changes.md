# Training Configuration Audit & Changes

## 1. Dataset & Paths
**Current:** `data_root = 'data/master_dataset/'`, `train.json`
**New:** `data_root = 'hybrid_dataset/Hybrid_V1/'`, `annotations/train_hybrid.json`
**Reason:** Transitioning from baseline standard dataset to the validated Hybrid_V1 dataset.
**Expected impact:** Model will train on carefully balanced original context and high-res SAHI slices.
**Possible downside:** Training epoch duration will roughly double since dataset size increased from 34k to 51k images.

## 2. Automatic Mixed Precision (AMP)
**Current:** Standard `OptimWrapper` (FP32)
**New:** `AmpOptimWrapper` (FP16/FP32)
**Reason:** Accelerates training on modern GPUs (Tensor Cores) and drastically reduces VRAM footprint.
**Expected impact:** ~1.5x to 2x faster training steps, allowing larger batch size or just faster epoch completion.
**Possible downside:** Minor risk of underflow/overflow gradients, though Swin+FasterRCNN is generally very stable with AMP.

## 3. Exponential Moving Average (EMA)
**Current:** No EMA
**New:** `custom_hooks = [dict(type='EMAHook', ema_type='ExpMomentumEMA', momentum=0.0002)]`
**Reason:** Averages model weights over time to stabilize training and improve testing AP, universally accepted as a free boost in CV.
**Expected impact:** +0.5 to +1.0 mAP increase, significantly smoother validation curves.
**Possible downside:** Marginally slower checkpoint saving; requires saving EMA weights alongside standard weights.

## 4. Multi-scale Training
**Current:** Static `Resize` at `(1333, 800)`
**New:** `RandomResize` uniformly sampling between `(480, 480)` and `(800, 800)`.
**Reason:** The dataset is naturally multi-scale. A dynamic input size makes the model robust to various drone distances. 640 is the native slice size, so bounding between 480 and 800 is mathematically optimal.
**Expected impact:** Improved generalization and AP for both small and large objects.
**Possible downside:** Varying batch memory requirements; worst-case VRAM peaks at 800x800 resolution.

## 5. PhotoMetricDistortion
**Current:** None (Only RandomFlip)
**New:** Added `PhotoMetricDistortion` (brightness, contrast, saturation, hue tweaks)
**Reason:** Aerial videos suffer from extreme lighting variance (clouds, sun glare, time of day).
**Expected impact:** Drastically better real-world generalization.
**Possible downside:** If values are too aggressive, it can wash out small targets. Using conservative default values.

## 6. Gradient Clipping
**Current:** Uncapped gradients
**New:** `clip_grad=dict(max_norm=35, norm_type=2)` inside `AmpOptimWrapper`
**Reason:** Swin Transformer architecture is notorious for loss spikes / diverging gradients early in training.
**Expected impact:** 100% protection against sudden NaN losses or destabilized learning rates.
**Possible downside:** Over-clipping can slow down convergence, but 35 is a highly permissive ceiling.

# Final Production Training Summary

The baseline training has been permanently retired. We are now running the ultimate Production Pipeline built specifically for the `Hybrid_V1` dataset.

### Pipeline Breakdown
- **Architecture:** Swin-T + Faster R-CNN
- **Optimization:** AdamW + CosineAnnealingLR (12 Epochs)
- **Dataset:** 51,081 Images (Original Context + Informative Backgrounds + Positive Slices)
- **Augmentation:** Multi-scale (480->800) + RandomFlip + PhotoMetricDistortion
- **Stability Mechanisms:** AMP + EMA + Gradient Clipping
- **Dataloader:** Shuffle=True (Native to MMDetection `train_dataloader` sampler)

### Time Estimation
At ~51,000 images per epoch, with a batch size of 2, that is 25,500 iterations per epoch.
Assuming 5 iterations/second with AMP, one epoch takes ~85 minutes.
Total training time for 12 epochs will be approximately **17 hours**.

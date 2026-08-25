# Risk Assessment

1. **Out of Memory (OOM) Risk (Low-Medium):** Multi-scale can push the max resolution to 800x800. Since we are using AMP, VRAM should easily stay below 12GB even for a Swin-T. If OOM occurs, upper scale limit can be capped at 736x736.
2. **Dataset Bias (Low):** The previous risk of 57% empty images dominating the loss has been mitigated by the `Hybrid_V1` adaptive sampling algorithm. The dataset is now dense with positive targets.
3. **Training Instability (Low):** Swin-T is historically brittle, but with the introduction of Gradient Clipping (`max_norm=35`) and Cosine Annealing, we have heavily fortified the training loop against divergence.

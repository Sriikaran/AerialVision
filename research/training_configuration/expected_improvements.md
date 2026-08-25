# Expected Metrics Improvements

By stacking these universally compatible enhancements, we mathematically isolate and target specific metrics:

1. **AP50 / AP50:95 (Overall):** +3 to +5 points. Driven by EMA weight smoothing and Multi-scale robustness.
2. **AP Small:** +10 to +15 points. Driven directly by the Hybrid_V1 SAHI slices guaranteeing high-resolution small-object presentation.
3. **Recall (AR):** +5 points. Driven by PhotoMetricDistortion preventing lighting-based false negatives.
4. **Generalization (Real-world Videos):** Drastically improved due to a combination of lighting distortions and preserving the macro-context of original 4K frames.

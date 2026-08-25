# Statistical Validation of Stabilization Strategies

This report uses non-parametric Wilcoxon signed-rank tests to determine whether the improvements in smoothness and lag are statistically significant across tracked objects.

## Sequence: drone_maneuver

### EMA vs NO_SMOOTHING

- **center_displacement_mean**:
  - ema: 15.2660 ± 10.0192
  - no_smoothing: 28.7328 ± 19.1893
  - p-value: 1.9531e-03 -> ✅ **Significant**
  - ema is Better by 13.4669
- **jerk_mean**:
  - ema: 10.2509 ± 14.1924
  - no_smoothing: 11.9316 ± 13.1284
  - p-value: 8.4570e-01 -> ❌ Not Significant
  - ema is Better by 1.6808
- **smoothness_index**:
  - ema: 13.8361 ± 15.6801
  - no_smoothing: 22.4193 ± 22.3980
  - p-value: 3.7109e-02 -> ✅ **Significant**
  - ema is Better by 8.5832
- **lag_index**:
  - ema: 1.4382 ± 1.2359
  - no_smoothing: 0.7785 ± 0.6246
  - p-value: 1.0547e-01 -> ❌ Not Significant
  - ema is Worse by 0.6597

### EMA vs KALMAN_EMA

- **center_displacement_mean**:
  - ema: 15.2660 ± 10.0192
  - kalman_ema: 21.9444 ± 15.0186
  - p-value: 1.9531e-03 -> ✅ **Significant**
  - ema is Better by 6.6784
- **jerk_mean**:
  - ema: 10.2509 ± 14.1924
  - kalman_ema: 8.6518 ± 13.2762
  - p-value: 2.7539e-01 -> ❌ Not Significant
  - ema is Worse by 1.5991
- **smoothness_index**:
  - ema: 13.8361 ± 15.6801
  - kalman_ema: 12.7523 ± 14.9738
  - p-value: 2.3242e-01 -> ❌ Not Significant
  - ema is Worse by 1.0838
- **lag_index**:
  - ema: 1.4382 ± 1.2359
  - kalman_ema: 0.8896 ± 1.1037
  - p-value: 1.9531e-03 -> ✅ **Significant**
  - ema is Worse by 0.5485

### EMA vs ONE_EURO

- **center_displacement_mean**:
  - ema: 15.2660 ± 10.0192
  - one_euro: 21.1946 ± 15.8729
  - p-value: 9.7656e-03 -> ✅ **Significant**
  - ema is Better by 5.9286
- **jerk_mean**:
  - ema: 10.2509 ± 14.1924
  - one_euro: 10.0587 ± 9.5991
  - p-value: 6.2500e-01 -> ❌ Not Significant
  - ema is Worse by 0.1922
- **smoothness_index**:
  - ema: 13.8361 ± 15.6801
  - one_euro: 17.2267 ± 16.9402
  - p-value: 1.6016e-01 -> ❌ Not Significant
  - ema is Better by 3.3905
- **lag_index**:
  - ema: 1.4382 ± 1.2359
  - one_euro: 1.1695 ± 0.4524
  - p-value: 6.9531e-01 -> ❌ Not Significant
  - ema is Worse by 0.2687

## Sequence: fast_flight

### EMA vs NO_SMOOTHING

- **center_displacement_mean**:
  - ema: 14.9029 ± 11.8431
  - no_smoothing: 32.2806 ± 23.9908
  - p-value: 1.2207e-04 -> ✅ **Significant**
  - ema is Better by 17.3777
- **jerk_mean**:
  - ema: 5.0353 ± 3.3061
  - no_smoothing: 5.7155 ± 7.0877
  - p-value: 9.0320e-01 -> ❌ Not Significant
  - ema is Better by 0.6803
- **smoothness_index**:
  - ema: 5.3720 ± 3.8544
  - no_smoothing: 12.1673 ± 13.3908
  - p-value: 6.7627e-02 -> ❌ Not Significant
  - ema is Better by 6.7953
- **lag_index**:
  - ema: 1.2984 ± 1.3026
  - no_smoothing: 0.4159 ± 0.3950
  - p-value: 1.2207e-04 -> ✅ **Significant**
  - ema is Worse by 0.8825

### EMA vs KALMAN_EMA

- **center_displacement_mean**:
  - ema: 14.9029 ± 11.8431
  - kalman_ema: 32.5715 ± 28.2453
  - p-value: 1.2207e-04 -> ✅ **Significant**
  - ema is Better by 17.6686
- **jerk_mean**:
  - ema: 5.0353 ± 3.3061
  - kalman_ema: 8.3438 ± 21.3802
  - p-value: 1.9373e-01 -> ❌ Not Significant
  - ema is Better by 3.3085
- **smoothness_index**:
  - ema: 5.3720 ± 3.8544
  - kalman_ema: 11.8555 ± 23.9056
  - p-value: 9.0320e-01 -> ❌ Not Significant
  - ema is Better by 6.4835
- **lag_index**:
  - ema: 1.2984 ± 1.3026
  - kalman_ema: 0.4554 ± 0.5023
  - p-value: 3.0518e-03 -> ✅ **Significant**
  - ema is Worse by 0.8430

### EMA vs ONE_EURO

- **center_displacement_mean**:
  - ema: 14.9029 ± 11.8431
  - one_euro: 20.3012 ± 16.2759
  - p-value: 1.0742e-02 -> ✅ **Significant**
  - ema is Better by 5.3983
- **jerk_mean**:
  - ema: 5.0353 ± 3.3061
  - one_euro: 6.4286 ± 5.6662
  - p-value: 7.6086e-01 -> ❌ Not Significant
  - ema is Better by 1.3934
- **smoothness_index**:
  - ema: 5.3720 ± 3.8544
  - one_euro: 8.3233 ± 7.9249
  - p-value: 4.1870e-02 -> ✅ **Significant**
  - ema is Better by 2.9512
- **lag_index**:
  - ema: 1.2984 ± 1.3026
  - one_euro: 0.9249 ± 0.2185
  - p-value: 4.1870e-02 -> ✅ **Significant**
  - ema is Worse by 0.3735

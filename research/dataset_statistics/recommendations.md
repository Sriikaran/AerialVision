# Empirical Recommendations

## Automatic SAHI Recommendation
Based strictly on the measured statistics, the SAHI parameters should be configured as follows:

- **Slice Size**: `640x640`
  - *Mathematical Reasoning*: 73% of the dataset images are already exactly 640x640. Using a slice size larger than 640 will result in heavily padded images, and using smaller slices (e.g., 256x256) will severely fragment the heavily dominant "Large" objects (mean area = 42,000 px²).
- **Overlap**: `0.25` (25%)
  - *Mathematical Reasoning*: 62.3% of objects touch the image edge. A strong overlap is required to ensure edge objects are fully enclosed in at least one slice without being violently truncated.
- **Minimum Visibility**: `0.5`
  - *Mathematical Reasoning*: Since objects are mostly large and square, a 50% visibility threshold ensures that any sliced bounding box retains enough context to be identifiable as a drone.
- **Negative Slice Percentage**: `0.1` (10%)
  - *Mathematical Reasoning*: The dataset already has an extreme negative imbalance (57% of full images are completely empty). When slicing, we will generate thousands of empty patches. We must heavily reject negative slices to prevent the background class from overwhelmingly dominating the training loss.
- **Hybrid Dataset Ratio**: `1:1`
  - *Expected Benefit*: Ensures the model trains on both full-context 4K images and SAHI-sliced images equally.
- **Drawbacks**: SAHI might actually be unnecessary. Since 85.5% of objects are "Large", slicing might degrade performance by arbitrarily cutting large objects into smaller, unrecognizable fragments.

## Augmentation Safety Analysis

| Augmentation | Status | Reasoning based on Dataset Statistics |
| :--- | :--- | :--- |
| **RandomFlip** | **SAFE** | Drones exhibit horizontal and vertical symmetry. Perfectly safe. |
| **PhotoMetricDistortion** | **SAFE** | Drones fly in varying lighting conditions (sky backgrounds). Safe and recommended. |
| **RandomCrop** | **RISKY** | 62.3% of objects touch the image boundaries. Random cropping heavily risks cropping objects in half, destroying bounding box integrity. |
| **Mosaic / MixUp** | **RISKY** | Since objects are mostly large (mean 200x189 px) and 73% of images are 640x640, applying Mosaic will crush these large objects down to 320x320 quadrants, artificially altering the scale distribution. |
| **MultiScale Training** | **NOT RECOMMENDED** | 73% of images are fixed at exactly 640x640. Rescaling them arbitrarily during training adds interpolation noise without exposing the model to genuine multi-scale features. |

## Anchor Assessment
**Conclusion: Default Anchors are Sufficient. Do NOT Tune.**
- *Reasoning*: The default Faster R-CNN anchors have aspect ratios of `[0.5, 1.0, 2.0]`. Our dataset's aspect ratio has a mean of `1.25` and median of `1.08`. This means the default `1.0` (square) anchor is practically a perfect fit. 
- *FPN Scaling*: Since 85.5% of objects are large, they will naturally map to the higher FPN levels (P4, P5, P6). The default anchor scales (e.g., `8`) applied to these higher FPN strides are mathematically sound for our object area distribution (mean 42,000 px²).

## Risks
The single largest risk exposed by this analysis is the assumption that this is a "small object" problem. It is mathematically not. We are dealing with a heavily background-dominant dataset consisting of large, truncated edge objects. If we proceed with aggressive small-object optimization (like 256x256 SAHI slicing), we risk heavily degrading AP.

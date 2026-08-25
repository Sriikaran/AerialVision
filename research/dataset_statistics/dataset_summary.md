# Top 10 Actionable Dataset Findings

1. **Zero Bird Annotations:** The dataset is entirely composed of Drones (59,241) and zero Birds. Any "Bird" class logic in the model should be removed or ignored, as it will never trigger validly.
2. **57% Empty Images:** The vast majority (24,713) of images are empty. This is an extremely high negative ratio. The model will heavily bias towards background. We must consider filtering out some empty images or applying a strict negative sample ratio during SAHI slicing to prevent class imbalance (background vs foreground).
3. **No "Small" Object Problem:** Despite assumptions, 85.5% of objects are "Large" (>96x96 px) and 14.1% are "Medium". Only 0.39% are "Small". **SAHI is likely NOT the primary bottleneck** for this dataset since standard Faster R-CNN handles large objects perfectly.
4. **Extreme Edge Truncation:** 62.3% of objects (36,966) touch the very edge of the image boundaries. This means objects are being heavily truncated. SAHI overlap must be significant, and training augmentations should not overly crop the edges.
5. **Standardized Resolution Dominance:** 31,964 images (73%) are exactly 640x640. Multi-scale training might not yield massive benefits if the dataset is already heavily standardized to a relatively small resolution.
6. **Square Aspect Ratios:** The mean aspect ratio is 1.25, and median is 1.08. Drones are almost perfectly square. We do not need extreme anchor aspect ratios (like 1:3 or 3:1).
7. **Dense Swarms Exist:** While 57% of images are empty, images that *do* contain objects often contain multiple (up to 11). 41.2% of images have multiple drones.
8. **No Dirty Data/Outliers:** There are 0 tiny boxes, 0 negative coordinates, 0 out-of-bounds boxes, and only 1 duplicate annotation. The dataset is exceptionally clean.
9. **No Sub-pixel Targets:** The minimum object width is 8.8px and minimum height is 10px. We do not have single-pixel targets.
10. **Anchor Tuning Unnecessary:** The default Faster R-CNN anchors are optimized for COCO (which has heavily small/medium objects). Given our objects are mostly large and square (mean area ~42,000 px²), the default anchors (with large scales) will map perfectly to our FPN levels without tuning.

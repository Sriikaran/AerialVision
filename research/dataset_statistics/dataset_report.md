# AerialVision Dataset Statistical Report

## Executive Summary
A comprehensive statistical analysis was performed on the `master_dataset` (43,319 images, 59,241 annotations). The analysis revealed several critical anomalies that completely alter the trajectory of the optimization pipeline. Most notably: the dataset contains 0 "Bird" annotations (it is 100% Drone), 57% of all images contain zero objects (background-only), and a staggering 62% of objects touch the image boundary. Furthermore, despite prior assumptions about "small objects", only 0.4% of the annotations meet the COCO definition of "Small" (< 32x32 pixels).

## Dataset Overview
- **Total Images**: 43,319 
  - Train: 34,655
  - Val: 4,332
  - Test: 4,332
- **Total Annotations**: 59,241

## Image Statistics
- **Empty Images**: 24,713 images (57.05%) contain exactly 0 annotations.
- **Single Object Images**: 730 images (1.69%) contain exactly 1 annotation.
- **Crowded Images**: 17,876 images (41.27%) contain multiple objects.
- **Objects per Image**: Mean = 1.37, Max = 11.
- **Resolutions**: 19 unique resolutions. The vast majority (31,964) are exactly `640x640`. 1,835 are `3840x2160` (4K), and 2,755 are `1400x1050`.

## Object Statistics & Class Distribution
- **Drone Annotations**: 59,241 (100%)
- **Bird Annotations**: 0 (0%)
- **Images with Both**: 0

## Bounding Box Statistics
- **Width**: Mean = 200px, Median = 202px, Max = 585px
- **Height**: Mean = 189px, Median = 186px, Max = 637px
- **Area**: Mean = 42,032 px², Median = 36,720 px²
- **Aspect Ratio**: Mean = 1.25, Median = 1.08. Mostly square.

## COCO Size Distribution
Based on absolute area:
- **Small (< 32²)**: 235 objects (0.39%)
- **Medium (32² to 96²)**: 8,354 objects (14.10%)
- **Large (> 96²)**: 50,652 objects (85.50%)

## Edge Object Analysis
- **Left Edge**: 13,464
- **Right Edge**: 11,828
- **Top Edge**: 12,019
- **Bottom Edge**: 11,212
- **Total Objects Touching ANY Edge**: 36,966 (62.3% of all objects).

## Outlier Analysis
- **Tiny Boxes (< 4x4)**: 0
- **Negative Coordinates**: 0
- **Out of Bounds**: 0
- **Zero Area**: 0
- **Huge Boxes (>80% of image)**: 4

## Duplicate Analysis
- **Identical Annotations**: 1 duplicate annotation found.

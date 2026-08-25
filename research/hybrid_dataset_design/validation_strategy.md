# Dataset Validation Strategy

Before any image or annotation is written to the final Hybrid Dataset JSON, it must pass the Validation Engine.

## Validation Checklist
1. **Broken Images:** Verify the image file can be decoded by OpenCV.
2. **Missing Images / Labels:** Ensure every `image_id` in annotations matches an existing image file.
3. **Negative Coordinates:** Reject any bounding box where `x_min < 0` or `y_min < 0`.
4. **Out-of-bound Boxes:** Reject any box where `x_max > width` or `y_max > height`.
5. **Zero-Area Boxes:** Reject any box where `width <= 1` or `height <= 1`.
6. **Visibility Thresholds (SAHI):** If a slice boundary cuts a box, compute the intersection area. If `intersect_area / original_area < minimum_visibility`, drop the annotation.
7. **Duplicate IDs:** Ensure all generated slice images and new annotations are assigned globally unique integer IDs.

## Annotation Handling for Slices
When a slice is generated at `(start_x, start_y)`:
- `new_x = max(0, original_x - start_x)`
- `new_y = max(0, original_y - start_y)`
- Recompute width and height based on slice boundaries.
- If the object is too tiny after boundary clipping, it is discarded.

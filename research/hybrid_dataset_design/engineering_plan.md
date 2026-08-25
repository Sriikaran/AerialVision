# Hybrid Dataset Engineering Plan

## 1. Parameters Strategy (Math over Guesses)
Instead of hardcoding SAHI parameters, they will be derived dynamically:
- **Slice Size:** Set to the median image resolution of the dataset (e.g., 640x640) to prevent upscaling noise.
- **Overlap Ratio:** Computed as `mean_object_width / slice_width`. If the average drone is 200px wide, an overlap of at least 200px (31%) is required to ensure no object is irreparably severed.
- **Minimum Visibility:** Fixed at 0.5 (50%). If less than half the drone is visible in the slice, it lacks enough context.
- **Negative Slice Ratio:** The total empty images will be capped at 10% of the positive images to aggressively balance the 57% baseline empty rate.

## 2. Empty Slice Policy
When SAHI generates a slice containing zero objects:
- If the original image was empty: Discard the slice (we use the original for background context).
- If the original image had objects, but this specific patch is empty: Keep it with a 10% probability. This provides hard negative mining (sky patches near drones) without overwhelming the dataset.

## 3. Size Estimation
- **Expected Original Images:** ~20,000 (Category A + C)
- **Expected Sliced Images:** ~30,000 (Category B + C)
- **Expected Total Images:** ~50,000 (A highly refined, lean dataset compared to a blind 200,000+ slice bloat).
- **Storage:** Hardlinking original images means only the ~30,000 slices consume space (approx ~3GB).

## 4. Real-world Deployment Goal
This pipeline ensures the model continues to see full 4K and 1080p frames (Originals), maintaining its ability to process macro-context, while injecting high-res patches of dense swarms (Slices). This directly reduces the train-inference distribution mismatch for future real-world aerial surveillance.

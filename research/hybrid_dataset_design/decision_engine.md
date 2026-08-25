# Decision Engine Categorization

## Category A: Keep Original Only
**Rule:** The image is kept exactly as is; no slices are generated.
**When:** The image contains exclusively "Large" objects (area > 96x96) that do not heavily touch the boundaries, OR it is a sampled empty image.
**Justification:** Slicing an image full of large objects risks unnecessarily fragmenting the targets, destroying the bounding box integrity without offering any resolution benefits.

## Category B: Generate SAHI Only
**Rule:** The original image is discarded from training; only the generated slices are used.
**When:** The image contains exclusively "Small" objects (area < 32x32), or it is an extremely dense swarm where global context provides no value compared to high-resolution local patches.
**Justification:** Original 4K images resized down to 640x640 during standard training will obliterate small objects. Only the high-res slices contain valid training signals.

## Category C: Keep Original + Generate SAHI
**Rule:** Both the original image and its slices are added to the dataset.
**When:** The image contains a mix of Large and Small objects, OR contains heavily edge-truncated objects that require both global context and padded local slices.
**Justification:** We need the original image so the model learns the macro-context for the large objects, and we need the slices so the model can resolve the small targets.

## Category D: Discard
**Rule:** The image is completely dropped.
**When:** Empty images that exceed the allowed negative-sample ratio.
**Justification:** 57% of the original dataset is empty. If we keep all empty images AND generate empty slices, the background class will completely overwhelm the foreground loss. We must intelligently discard excess empty images.

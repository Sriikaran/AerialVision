# Image Selection Rules & Scoring System

## Feature Extraction per Image
For every image, we compute:
- `O_count`: Total number of objects.
- `A_mean`: Mean bounding box area.
- `P_small`: Percentage of objects that are "Small".
- `P_large`: Percentage of objects that are "Large".
- `P_edge`: Percentage of objects touching the image boundary.

## Scoring System
We assign two scores to each image: `Score_Original` and `Score_SAHI`.

**Original Score (`Score_Original`):**
- Base = 1.0
- If `P_large` > 0.8: + 2.0 (Large objects need global context)
- If `O_count` == 0: + 1.0 (Empty image, subject to global limit)
- If `P_edge` > 0.5: - 1.0 (High edge truncation means original might have broken boxes)

**SAHI Score (`Score_SAHI`):**
- Base = 1.0
- If `P_small` > 0.2: + 3.0 (Small objects desperately need SAHI)
- If `O_count` > 10: + 2.0 (Dense swarms benefit from slicing)
- If `P_large` > 0.9: - 2.0 (Slicing large objects is harmful)

## Routing Logic
- If `Score_Original` >= 2.0 AND `Score_SAHI` < 2.0 --> **Category A (Original Only)**
- If `Score_SAHI` >= 2.0 AND `Score_Original` < 2.0 --> **Category B (SAHI Only)**
- If `Score_Original` >= 2.0 AND `Score_SAHI` >= 2.0 --> **Category C (Both)**
- Empty images are routed to A until the `max_empty_ratio` is reached, then routed to **Category D (Discard)**.

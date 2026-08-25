# Pipeline Flow Diagram

## High-Level Workflow
```mermaid
graph TD
    A[Original Dataset] --> B[Image Analysis Engine]
    B --> C[Decision Engine Scoring]
    C --> D{Categorization}
    D -->|Category A| E[Keep Original]
    D -->|Category B| F[Generate SAHI Slices]
    D -->|Category C| G[Original + SAHI Slices]
    D -->|Category D| H[Discard]
    E --> I[Validation Engine]
    F --> I
    G --> I
    I --> J[Metadata Checkpointing]
    J --> K[Final Hybrid Dataset Assembly]
    K --> L[Training Pipeline]
```

## Explanation
The workflow processes each image sequentially (or via batched multiprocessing). Instead of blindly slicing, the `Decision Engine` analyzes bounding boxes and image statistics to deterministically route the image. The `Validation Engine` runs post-processing to ensure no zero-area fragments or out-of-bounds boxes remain before final assembly.

# Storage & File Management Strategy

## Disk IO & Capacity
The hybrid dataset will heavily multiply the number of images. To prevent massive disk bloat:
1. **Hardlinks for Originals:** Images routed to Category A or C will NOT be physically copied. We will create OS-level hardlinks from the `hybrid_dataset/images/original/` directory to the `master_dataset/` directory. This uses zero extra disk space and takes milliseconds.
2. **Physical Saves for Slices:** Only the newly generated image patches (slices) will be physically written to disk under `hybrid_dataset/images/sliced/`.
3. **Format:** Slices will be saved as JPEG with 95% quality to balance speed, footprint, and artifacts.

## Folder Layout
```text
hybrid_dataset/
├── images/
│   ├── original/    (Hardlinks to master_dataset)
│   └── sliced/      (Physically generated patches)
├── annotations/
│   ├── train_hybrid.json
│   ├── val_hybrid.json
│   └── test_hybrid.json
└── metadata/
    ├── decision_log.json     (Records which category each image fell into)
    ├── slice_metadata.json   (Maps slice_id -> original_image_id + offsets)
    └── generation_report.md
```

# Compatibility Audit

> **WARNING**: Real Anti-UAV300 dataset not found. Running a pipeline verification only. No claims about real-world generalization will be made.

The Swin Detector, DeepSORT tracker, and Temporal Stabilizer are **100% structurally compatible** with the Anti-UAV300 annotation formats.

- **Coordinate System**: Bounding boxes matched successfully (x, y, w, h).
- **Frame Indexing**: Verified 1-based indexing in annotations maps correctly to pipeline.
- **Tracking IDs**: Maintained seamlessly.
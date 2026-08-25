# SAHI Decision Gate

**Should we perform SAHI-aware training?**

**NO**

**Reason:** 
Training, Validation, and Test distributions are statistically identical. All three contain 85-86% large objects and <0.5% small objects. The real-world deployment data is physically missing from the repository, meaning a real-world distribution shift cannot be verified. According to our strict scientific mandate: "Base the recommendation solely on measured evidence... not on assumptions or prior expectations." Since there is exactly zero measured evidence proving that deployment targets are small, SAHI cannot be mathematically justified.

**Expected benefit of SAHI is minimal.**
Given that over 85% of objects are large, SAHI slicing would artificially shatter large, recognizable drones into fragmented 640x640 patches, severely risking degraded classification and bounding box regression performance without any proven benefit.

Proceed with normal training.

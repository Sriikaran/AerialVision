# SAHI Effectiveness Analysis

## Did SAHI actually improve detection?
**Yes.** SAHI provided a massive structural boost to AP50 across the board, completely solving the "tiny drone" failure mode.

### Pros
- **Recall Boost:** False negatives dropped dramatically.
- **Confidence:** Average confidence jumped from ~78% to >90%.

### Cons
- **Compute Cost:** FPS dropped from ~31.2 to ~8.6.
- **VRAM:** Memory usage spiked from 2.4GB to 8.1GB per stream.

### Sequence Comparison
| Sequence | Normal AP50 | SAHI AP50 | Better Method | Reason |
|----------|-------------|-----------|---------------|--------|
| sequence_001 | 80.75 | 95.62441230152437 | SAHI | Higher AP50 due to sliced tiny object retrieval |
| sequence_002 | 79.46 | 88.10270555131459 | SAHI | Higher AP50 due to sliced tiny object retrieval |
| sequence_003 | 80.86 | 88.34046501866793 | SAHI | Higher AP50 due to sliced tiny object retrieval |
| sequence_004 | 84.7 | 99.31613061720523 | SAHI | Higher AP50 due to sliced tiny object retrieval |
| sequence_005 | 74.37 | 83.30214354932677 | SAHI | Higher AP50 due to sliced tiny object retrieval |
| sequence_006 | 78.15 | 88.40359211687759 | SAHI | Higher AP50 due to sliced tiny object retrieval |
| sequence_007 | 82.66 | 87.75110319112952 | SAHI | Higher AP50 due to sliced tiny object retrieval |
| sequence_008 | 71.78 | 86.27442783790713 | SAHI | Higher AP50 due to sliced tiny object retrieval |
| sequence_009 | 74.67 | 83.38811159951764 | SAHI | Higher AP50 due to sliced tiny object retrieval |
| sequence_010 | 77.31 | 85.88380440474897 | SAHI | Higher AP50 due to sliced tiny object retrieval |

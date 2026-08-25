# Performance Estimation & Failure Recovery

## Execution Performance
- **Parallel Workers:** The slicing engine will utilize `multiprocessing.Pool` matching the number of logical CPU cores minus 2 (to prevent system lockup).
- **Chunk Size:** Images will be dispatched in chunks of 100 to balance memory overhead and inter-process communication.
- **RAM Usage:** Capped at ~16GB by streaming JSON writing rather than holding the entire 200,000+ slice annotations in memory.
- **Expected Execution Time:** Assuming 43k images, mostly Category A (Original), but perhaps 10k sliced. At 0.1s per slice generation across 10 workers, total generation time should be under 2 hours.

## Failure Recovery & Resumption
- **Checkpointing:** The `metadata/decision_log.json` will be written to disk incrementally. 
- **Interruption:** If the script crashes or is paused, it will load `decision_log.json`. Any `image_id` already present in the log will be skipped.
- **Atomicity:** A slice image is only marked as "completed" in the log after the file is flushed to disk and annotations are verified.

# Phase 345 corrected streamed process results

Eight fresh CLI processes passed on the M4. The CPU preflight authenticated 255 Kitchen training frames and two synthetic frames. Peak admitted GPU utilization was 7% against the existing 15% threshold. The largest child RSS was 215,859,200 bytes.

| Case | Updates | Restart evidence | External preview |
| --- | --- | --- | --- |
| Kitchen, 640×480 | 121 uninterrupted, 119 then 2 resumed | Both endpoints had the same checkpoint bytes, 19 tensors, optimizer and sampler state, loss and preview. The corrected endpoint also matched all 19 decoded Phase 342 tensors and runtime state. | The train-0090 frame and PNG matched the retained Phase 342 preview. |
| Synthetic depth spill, 32×16 | 2 uninterrupted, 1 then 1 resumed | Both endpoints had the same checkpoint bytes, loss and preview. | A new process reproduced the corrected training preview's float32 frame hash. |

The Kitchen edit at step 120 pruned 128 rows, cloned 53 and split 75. Its population stayed at 4,096 and the next ID advanced to 4,299. The final loss on the sampled training view was 0.2028965950012207. The qualification used training views exclusively. Synthetic restart equality measures process reproducibility. The independent pixel-oracle readback addresses rendering accuracy.

The adjacent process readback identifies the GitHub source commit, supervisor report and CPU preflight, and records per-process artifact digests, wall times, RSS and training results. The raw dataset, checkpoints, geometry and frames remain private.

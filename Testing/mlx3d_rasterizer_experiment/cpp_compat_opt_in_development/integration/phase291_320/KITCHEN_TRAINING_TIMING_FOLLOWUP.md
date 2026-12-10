# Follow-up on the Kitchen training elapsed limit

The frozen Phase 332 comparison took 8.21% longer at the median, above its 5% limit. Phase 334 measured a held-out PSNR gain of about 3.37 dB at both fixed work and matched time. The timing limit keeps the deterministic shuffle route opt-in. [Phase 332 readback](phase332_kitchen_archive_replay_readback.json) · [Phase 334 readback](phase334_kitchen_final_readback.json)

The retained worker clocks localize the extra time to the synchronized optimizer steps. For each worker, sum the saved per-step milliseconds and sum the periodic development observation duration from the model-ready to the observed timestamps. Subtract both totals from adjusted elapsed time to obtain the remaining supervisor, sampling and Python overhead inside that clock. The archive pauses are already excluded. The three seed pairs assign at least 97% of net elapsed difference to synchronized steps, with similar results after excluding the first five updates and scheduled edit steps.

| Seed | Full elapsed increase | Synchronized step increase | Development scoring increase | Remaining clock increase |
|---:|---:|---:|---:|---:|
| 20402 | 0.8930 s | 0.8689 s | 0.0346 s | −0.0105 s |
| 20403 | 1.1315 s | 1.1041 s | 0.0214 s | 0.0060 s |
| 20404 | 0.8166 s | 0.7965 s | −0.0006 s | 0.0207 s |

Warm non-edit median steps were 15.62/17.31 ms, 15.48/17.54 ms and 15.83/17.17 ms for control and candidate. The observed routes used different schedules and trajectories, so these clocks identify the part of the loop to profile. They do not isolate a kernel. Compute these values from each Phase 332 worker's retained `result.steps`, `result.curve`, and `result.elapsed_seconds`. The readback binds the exact worker report hashes. [Phase 332 replay contract](PHASE332_KITCHEN_ARCHIVE_REPLAY_CONTRACT.md)

1. In the existing serial M4 queue, compare synchronized updates from one authenticated training checkpoint, the same three training cameras and targets, and the same unchanged state for each trial. Choose the cameras before timing to represent low, middle, and high tile-list sizes. Alternate the two backward routes after an explicit warm-up. Capture a normal uninstrumented synchronized step alongside the diagnostic graph. Keep the host admission and memory limits.
2. Separately time projection and packed tile planning, compositing, loss, backward factor generation, per-interaction partial reduction, grouping sort and Gaussian reduction. Materialize at each diagnostic boundary and report those timings separately from the normal step. Record tile interactions, memory peak, clamp fallback evidence and paired numerical outputs. Run the corrected key path separately where its qualification applies.
3. If grouping accounts for a meaningful part of the gap, first test stable sorting on Gaussian IDs. On an MLX build with verified equal-key stability, sorting by ID keeps the original interaction order within each ID, matching the current composite key. Check exact order and gradients on repeated IDs, missing IDs, empty cases, and dense real lists before timing the route. A kernel change requires new recovery, capacity and paired development qualification under the original 1.05 elapsed limit. [Deterministic reduction audit](PHASE321_PRODUCTION_READINESS.md)

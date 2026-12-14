# Phase 495 · Does moving a host check move the timing spike?

Use the [494 design](PHASE494_CONTRACT.md) with the sixteen-warmup arm in both conditions. Match the 418 states, wheels, inputs, jobs, synchronization and exactness controls. Retain the extra samples even if 494 does not qualify. This experiment tests check placement, never a kernel or speed claim.

Repeat AB BA BA AB with four independent pairs, serial guarded workers and separate leases. Require both preflights and independent review. Preserve thermal, admission, memory and competing-worker checks including both state ends. Add a check at measured sample 12 to both arms and both states to bound all intervals. A checks before measured sample 6, B checks before measured sample 5 instead. Every gap is at most seven updates. Zero-based allocator read positions follow.

- A uses 0, 14, 28, 42, 54, 56, 69, 70, 84, 96, 98, 111.
- B uses 0, 14, 28, 40, 54, 56, 69, 70, 82, 96, 98, 111.

Require 112 allocator reads, 56 tile calls, 70 filter-axis pairs, all original parity gates and 12 host checks per worker. Retain all full and fenced samples. For each state and adjacent pair compute (B5/B6)/(A5/A6) from synchronized full-step durations. Require ratios above 1 in every pair and median at least 1.10 independently for both states to identify a position effect. Report sample 12, p90, spread, active triplet symmetry and leader consistency separately. Keep the 494 stability gates. Do not infer the underlying hardware cause, remove safeguards or exclude any sample. If the position effect is absent or ambiguous, leave the timing mechanism open. Do not promote a kernel on this evidence.

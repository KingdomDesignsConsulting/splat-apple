# Phases 213–218 bounded cloning and Adam remapping

The adapted growth experiment applied a single bounded population edit after step 120 in 360-step matched pairs on Fern and Bonsai. Stable rank of the sum of squared position gradients over steps 113–120 selected up to 256 visible contributors. The parent and clone use half the original optical-density parameter, with survivors in input order and appended clones in rank order with new monotonic IDs. Survivor Adam moments and counters persist and children begin with zero moments. The worker asserts exact survivor moments, exact zero child moments, and stable survivor IDs. The CPU tests also verify compaction order, no-op identity and rejection of invalid plans.

| Scene | Growth | Fixed train dB | Growth train dB | Fixed held dB | Growth held dB | Held delta dB | Fixed s | Growth s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fern | 2,048 → 2,304 | 22.660 | 23.030 | 21.740 | 22.159 | +0.419 | 12.30 | 13.10 |
| bonsai | 2,048 → 2,304 | 18.544 | 18.552 | 14.541 | 14.708 | +0.168 | 14.24 | 13.64 |

This is one cloning rule with one seed per scene. Broader densification, online pruning, splitting, GPU population construction and dynamic recovery remain deferred. The integrated API uses fixed population. The report retains both matched quality curves and the event hashes. Stage memory and per-step timings remain in the worker reports. Three held-out target/render views per run were retained locally. The shared worker logs record their locations and the result records their RGB digests.

[Audited growth matrix](qualification_evidence/phase201_230/phase218_growth_1_audited.json) · [Raw trials](qualification_evidence/phase201_230/phase218_growth_1.json)

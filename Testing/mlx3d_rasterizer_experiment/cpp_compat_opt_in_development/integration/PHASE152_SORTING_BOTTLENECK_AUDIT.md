# Phase 152 synchronized sort attribution

**PASS** with 18/18 verified comparison workers at publication. The integrated frame is profiled with explicit host evaluation. Instrumented and uninstrumented images match. Sort totals include nested histogram, scan, scatter and mask evaluation; these figures are not additive GPU telemetry. MLX fallback combines mask and sort at range construction. The specialized final pass remains in sort total.

| Stage (ms) | Small | Full HD | High resolution |
|---|---:|---:|---:|
| compositing | 1.482 | 138.148 | 279.309 |
| depth_order_prefix_and_expand | 0.839 | 18.884 | 32.547 |
| geometry | 0.724 | 3.038 | 3.854 |
| mask_and_key_input | — | 9.581 | 20.292 |
| mlx_sort_and_mask | 0.901 | — | — |
| radix_histogram | — | 101.838 | 269.032 |
| radix_scan | — | 7.480 | 13.736 |
| radix_scatter | — | 47.245 | 114.999 |
| ranges | 0.709 | 2.126 | 3.600 |
| tile_sort | — | 179.949 | 400.934 |

The synchronized Full HD profile ranks histogram work first, scatter/write traffic second, and mask/key materialization third among the individually timed sorting substages. Preserve stable ordering and sentinel behavior when evaluating histogram traffic or fewer full-buffer passes. Evaluate mask fusion after larger costs because its measured contribution was smaller. Profiler barriers stay in the measurement script.

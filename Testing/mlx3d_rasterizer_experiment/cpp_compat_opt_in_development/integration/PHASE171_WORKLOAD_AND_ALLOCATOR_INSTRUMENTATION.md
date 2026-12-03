# Phase 171 workload and allocator instrumentation

**Qualified for the measured dense QHD replay.** The host-only copy of already synchronized native counters took a median 0.233 µs per lookup. The separate diagnostic probes synchronize after geometry, expansion, sorting, tile range construction and compositing. The baseline and probe RGB are identical in all 12 workers. Stage memory observations are process allocator samples taken at the stated boundaries. They do not assign the allocator high-water mark to one kernel.

The probes measured 65,401,643–65,469,442 active duplicates and 3,271,106–3,274,496 sentinel slots. The geometry counts and summed tile ranges agreed with the native duplicate counter. Projected population was 700,000–700,000 and median maximum tile occupancy was 19,402. Useful projected population means positive native tile count. Separate offscreen, invalid covariance, and depth rejection categories, per-pixel visits, and physical DRAM traffic remain unavailable in this probe.

Construction, update, and release lifetime observations are in the raw worker records. The baseline renderer has no diagnostic synchronization added.

The instrumented frame versus its uninstrumented repeated-camera sample had a median wall-time delta of -0.938 ms, spanning -130.786 to +138.792 ms. This comparison measures the diagnostic in context and includes run-to-run GPU variation.

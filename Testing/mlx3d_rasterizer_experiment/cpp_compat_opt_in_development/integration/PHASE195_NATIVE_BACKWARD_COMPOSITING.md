# Phase 195 native backward compositing

The MLX custom VJP invokes a per-pixel Metal kernel. Backward recomputes the accepted contributor prefix and reverses it with reconstructed transmittance and a running suffix. It uses atomic float additions for cross-pixel reduction. This avoids a per-pixel tape and preserves gradients beyond the legacy 256-entry storage ceiling. The experiment retains the original training projection and tile ordering. Background is differentiated in the primitive.

Both corrected workers passed 14 projected cases. Maximum RGB difference from the float64 training oracle was 2.8386e-07. The first attempt failed at shader compilation because small MLX arguments used the constant address space. A templated helper fixed the address-space mismatch. Both the failed source and command log are retained. The numerical contract stayed fixed.

For the multi-pixel overlap fixture, the warmed median was 0.879 ms for forward and 0.994 ms for forward plus VJP. The latter includes recomputation. Atomic accumulation is qualified numerically and can reorder sums. The raw evidence records the timings for every case and all four repetitions.

# Phase 174 runtime telemetry and resource safeguards

**Qualified as a separate opt-in wrapper** on this source checkout. The readback-free path copies native counts, records requested sort selections, serializes logical component sizes and reports elapsed render-call time. Its warmed paired median delta versus Phase 155 was -0.156 (-36.332 to +18.375) ms in mixed-mode replays. The loop microbenchmark in Phase 171 measures the basic counter copy separately.

The optional budget independently limits Gaussian count, image pixels, sorted slots and logical workspace. A projected duplicate limit reads a 64-bit sum after geometry and before expansion. This deliberately introduces synchronization only for callers who configure that limit. The runtime raises a recoverable WorkloadLimitError and leaves scene replacement and frame state transactional. Existing lower-level behavior still governs limits the wrapper cannot observe before allocation.

All 12 replay jobs tested rejected scene count, pixel count, sorted capacity, and projected duplicates. Each then rendered an allowed frame matching its Phase 155 reference. The wrapper passed 65 fresh API contracts. A configured budget never adapts resolution or prunes contributors.

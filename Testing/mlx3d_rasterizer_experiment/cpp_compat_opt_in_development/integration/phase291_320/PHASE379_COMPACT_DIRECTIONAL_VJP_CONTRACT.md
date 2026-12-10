# Phase 379 compact-list directional VJP

Compare the integrated v4 renderer and its world-parameter VJP for original and compact memberships at the two retained Phase 368 Kitchen and Room positions. Phase 373 removed 267,612 of 668,797 Kitchen interactions and 18,010 of 64,085 Room interactions. CPU preflight authenticates the original and compact membership arrays and offsets, verifies relative order and membership against the Phase 372 omission certificate, and checks that the active controls and exact RGB survive. Phase 375 supplies archived v4 gradients, RGB, and selected-row traces for the original lists.

Each scene runs in a fresh guarded worker with the same parameters, camera, and loss and signed cotangents. Both arms run the real planner and verify its original output against Phase 368. During the compact arm, a scoped test hook returns the exact retained Phase 373 arrays from the planner call. The unmodified v4 render and pullback execute on the two lists. A separate hook verifies the actual directional replay inputs and selected rows against the retained evidence. The expected selected rows are 713 in Kitchen and 298 and 2209 in Room.

The gate requires exact float32 RGB and all five world-gradient fields for both cotangents in each scene, original-arm parity with Phase 375, and matching directional masks and direct-world gradients. It also requires the original plan and the replay inputs to match their respective references. The artifact stores every rendered and gradient array for both arms and reports nonfinite data and exact float32 differences for every field. Numerical mismatches are retained as completed diagnostic evidence with a failed gate.

The test uses archived training parameters, camera metadata, and decoded cotangents. It performs zero source-image or prepared-target pixel reads and zero optimizer updates. Both workers share the 15% GPU admission threshold used with Flash-iOS. Phase 373's failed two-scene cost gate still governs adoption of this compactor. This test measures gradient equivalence only.

- [CPU preflight](phase379_compact_directional_cpu_preflight.json)
- [Phase 373 native cost readback](phase373_native_compaction_cost_readback.json)

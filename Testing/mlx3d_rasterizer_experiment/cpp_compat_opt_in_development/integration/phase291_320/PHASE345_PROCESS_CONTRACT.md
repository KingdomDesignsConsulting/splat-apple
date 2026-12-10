# Phase 345 corrected streamed process qualification

Run eight fresh supervised CLI processes under the Phase 342 lease, isolated wheels, memory limits and 15% admission ceiling. Each case runs uninterrupted, interrupted, restored, and public preview processes in order. The two endpoint checkpoints must be byte-identical within each case. Check preview descriptor bytes, float32 frame hash, state, sampler order, events and receipt checksums. Keep input and output arrays private.

| Case | Updates | Preview | Comparison |
| --- | --- | --- | --- |
| Kitchen SH0, 4096 points, 640×480 | 121, 119, 2 resumed | train-0090 | All 19 tensors bytewise and all header fields except backend-bound identity match the published Phase 342 endpoint. Step 120 event and public PNG match Phase 342. |
| Synthetic, 128 points, 32×16 | 2, 1, 1 resumed | train-0000 | Phase 343 even-spill with 126 opacity-suppressed points at depth 16. The uncorrected float32 upper quantized depth reaches 2³². Independent CPU readback compares the corrected preview with true tile/depth ordering. |

Kitchen v3 reuses the Phase 341 training-only storage and changes only descriptor version/backend, with canonical JSON encoding. The CPU preflight verifies every target for both fixtures. Physical training authenticates each consumed target. The fixture preparation, CPU preflight and physical campaign each require fresh output paths. The independent CPU readback is required before promotion.

Use the Phase 342 Python environment. Prepare with prepare_phase345_keyfix_streams.py --kitchen "$KITCHEN_PHASE341_PREPARED" --out "$PHASE345_FIXTURES". Set PHASE342_ENDPOINT to the retained reference model matching phase342_streamed_benchmark_readback.json. Run run_phase345_corrected_streams.py --cpu-preflight --out <fresh-json> followed by run_phase345_corrected_streams.py --attest-m4 --out <fresh-json> under the physical queue coordinator.

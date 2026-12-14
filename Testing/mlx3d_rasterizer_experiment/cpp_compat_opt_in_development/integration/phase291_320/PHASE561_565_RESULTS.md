# Phases 561–565 · Verified bounded Metal training

The native fixture has twelve rows, a synthetic 64 × 36 target, six compute kernels and a fixed camera. The optimizer scales the learned covariance, holding the 0.3 pixel variance bias fixed. It updates color, opacity and footprint size. Position, depth order and the training camera remain fixed. CPU central differences covered 60 terms with maximum absolute error 6.16e-9. The compiled original CPU learner agreed with the float64 final state within 1.80e-7. A separate float32 emulation tested the kernel math, including support and occlusion. It is evidence about the math before Metal execution.

The signed native preflight authenticates 79 sources, a fixed fixture and shaders. It rejected six malformed inputs and four altered traces. CPU preflight 6be972699562abca9f439997e109a94bda1006343edf00d6a1f10b60787ecd45. See the [qualification commands](../../../../../Native/FlightTrain/README.md). This experiment uses no scene photographs. Its cost is independent of Room and Kitchen model size.

## M4 replay and restart

Four fresh processes with closed leases and five-second breaks for Triangle Splatting. Total 30 synchronized fixture frames. Full A and full B produced the same trace and checkpoint. The independent five-frame prefix and cold suffix concatenate byte-for-byte to the uninterrupted result. The prefix checkpoint is at the boundary between five-observation accumulation batches. Exactness covers this boundary and fixed camera only.

Maximum error against the CPU oracle was 4.3580e-7 in RGB, 1.1988e-3 in accumulated gradients and 2.0205e-7 in parameter state. The measured loss for the first and last rendered samples was 1.307976 and 0.608129. Each frame was compared at the correct pre-update state. Final checkpoint 1f3f315b88b511a30d60b4bc19b7bc11746208390f51ef83c37339484a525e4e.

| Worker | Admission pair (%) | Peak GPU bytes | Child peak RSS bytes | SHA-256 |
|---|---|---:|---:|---|
| fullA | 13, 12 | 1998848 | 19726336 | 25723109af9144c99cfae6a9fee83ccceb1ccab900f5776f6400f8e9c7461e95 |
| prefix | 12, 13 | 1998848 | 19726336 | ff33d4c5c2bab00bcaeba1ef685596b62c732acea70af0172eb4b4a9836e5365 |
| suffix | 12, 12 | 1998848 | 19726336 | bb63fd619ce8b23e954b0cc982a89cc61cb751d6d557dc910b99edc6f4d2196f |
| fullB | 13, 13 | 1998848 | 19726336 | e188853098e2264d8668ef3a29f26a35ac57caec9824f4b81554b0d9fb2de86b |

The fixture does not establish scalable memory, convergence, position gradients, interactive quality, or production training throughput. The per-pixel reduction is a reference for later tests. Keep viewer 0.6 for interactive use. Native receipt SHA-256 0a73f872d169177ed8afa51621016f841f7b74be7157b7f3221f083c80a649cb.

## Decisions

- 561 · PASS. Independent CPU float64 oracle, numeric gradients and original CPU learner match.
- 562 · PASS · FIXTURE. Verified buffer-resident parameters, target and trace workspace on M4.
- 563 · PASS · FIXTURE. Forward image and exact support matched CPU reference thresholds.
- 564 · PASS · FIXTURE. Deterministic color, opacity and footprint gradients matched CPU tolerances.
- 565 · PASS · FIXTURE. Full replay and cold recovery matched byte-for-byte. Begin higher-resolution preparation before scaling training.

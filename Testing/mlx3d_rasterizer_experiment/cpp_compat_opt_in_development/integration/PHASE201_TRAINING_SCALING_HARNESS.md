# Phase 201 training scaling harness

The control is the Phase 200 training source at `a1ad058ba912056b1f15414ac1243494d71dd356`. It projects with MLX and differentiates a native projected compositor. Tile counts and active counts each cross to the host. The original planner rejects `population × tile count > 2,000,000` before checking actual overlaps. The dense reference also guards `population × width × height > 2,000,000`. Both guards remain in the control.

The measured optimizer is fixed-population float32 Adam over position, log-scale, quaternion, opacity logits and SH degree-zero RGB. The renderer computes first-order gradients with discrete visibility, depth ordering and cutoff decisions held fixed. Atomic accumulation allows small run-to-run floating-point variation. The version-one checkpoint loader permits 1–8,192 Gaussians.

The source-bound harness separates initialization, initial quality, first step, warmed steps, stage probes, periodic quality, checkpoint recovery and total training time. Worker outputs include array digests, normalized loss and quality, device memory and process RSS. Camera IDs, image hashes and point-cloud selection hashes establish real-scene identity. Each worker launches in the pinned isolated environment after two readings at or below 35%, separated by at least two seconds, with at least 20% free system memory. The inherited lease and four-second settling period serialize controlled GPU work. Cache and observed-memory ceilings are 6 and 13 GiB.

[Harness](run_phase201_foundation.py) · [Audited scale matrix](qualification_evidence/phase201_230/phase202_scaling_1_audited.json) · [Phase 200 baseline](PHASE200_FINAL_TRAINING_QUALIFICATION.md)

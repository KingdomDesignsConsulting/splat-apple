# Phase 412 · Sustained Kitchen fixed-filter qualification

Test whether the [fixed-state benefit](PHASE410_411_FILTER_COST_RESULTS.md) at 2344e1fcbcd870476a43f41a70be7552e7472a39 survives a complete prepared trajectory and cold recovery. Use the [Phase 403 protocol](PHASE403_KITCHEN_SUSTAINED_TILES_CONTRACT.md) with the Phase 401 subgroup tile kernel in both arms. A uses the Phase 387 compact loss. B changes only its forward Gaussian filtering to Phase 409. Keep the three-lane pullback, optimizer, schedule and data unchanged. Checkout scope only.

## Frozen acceptance

- Kitchen seed 20402, 4,096 start, 255 training cameras at 640 × 480. Six fresh serial workers. Two full 600-step pairs in A/B then B/A order, then B from the authenticated Phase 376 step-119 prefix to 600, then a separate corrected preview of the resumed endpoint.
- Require actual route evidence, exact camera order, directional and backward traces, five population edits, wraps at 256 and 511, selected signed loss, RGB and five-gradient samples across full arms and overlapping cold suffix. Require all four independent prefixes, all five endpoints, complete checkpoint bytes including 19 fields, preview descriptors and the public float frame, decoded RGB and PNG to match their controls. This is sampled output parity, not an archive at every step.
- Time the instrumented training interval, excluding one symmetric prefix serialization and hashing pause in each full arm. Include first dispatch, trace counters, per-update allocator checks and periodic host checks every 20 updates. Exclude separate setup, cold continuation and public preview. Only exact evidence can pass cost. Require median paired B/A ≤0.98, max/min pair ratio ≤1.10 and max/min time within each arm ≤1.15. No extrapolation to quality or deployment.

Use the existing exclusive machine-wide lease, inherited child ownership and competing process checks including Triangle testing. One worker at a time. Require two consecutive utilization readings ≤15% at least two seconds apart, resetting on busy, free system memory ≥20%, clean thermal status, four-second settling and bounded retries. Retain the 6 GiB cache, 13 GiB observational active plus cache ceiling, two-million interaction and replay bounds and 240-second installed or training CLI timeout. Monitor live memory and thermal state during long runs. Stop on nonfinite state, resource failure or instability. Preserve failures and classify contention as incomplete. No raw, development or final image reads.

## GPU admission clarification

After the [initial pre-lease stops](PHASE412_ADMISSION_READBACK.md), the owner directed that unrelated processes should not veto admission. Check the shared lease, active GPU worker signatures and the two measured utilization samples. A background test, build or controller wrapper alone does not establish GPU contention. Preserve all prior resource limits, timing gates and competing GPU worker checks. Apply this scope to the later Room and installed trials too.

## Reproduction

Use Phases/active and the pinned M4 splat_apple environment on macOS 26.7.3 arm64, CPython 3.13.15, MLX and MLX-Metal 0.32.4 and MLX3D 0.3.0. Keep commands, reports and artifacts private. Each native campaign requires independent preflight review and lead queue clearance.

```sh
umask 077
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE376_INPUT_ROOT="$p"
export PHASE376_DESCRIPTOR="$p/phase376-directional-full-budget-fixture-20261209-180126/descriptor.json"
export PHASE389_P376_REPORT="$p/phase376-directional-full-budget-20261209-180332.json"
export PHASE388_P387_REPORT="$p/phase387-three-lane-20261211-093000.json"
export PHASE403_P401_REPORT="$p/phase401-kitchen-20261211-225238.json"
export PHASE412_P410_REPORT="$p/phase410-kitchen-20261214-080240.json"
export PHASE412_P411_REPORT="$p/phase411-room-20261214-080240.json"
run_id="$(date -u +%Y%m%d-%H%M%S)"
python -B "$d/run_phase412_kitchen_sustained_filter.py" --cpu-preflight --out "$p/phase412-cpu-$run_id.json"
python -B "$d/run_phase412_kitchen_sustained_filter.py" --attest-m4 --out "$p/phase412-kitchen-$run_id.json"
```

# Phases 446–450 · Sustained separable filter adjoint

Compare checkout training with the Phase 409 forward and Phase 401 subgroup tile kernel in both arms. A retains the Phase 387 compact pullback. B uses the globally exact descending input adjoint from Phase 423. Preserve all qualified sources, package contents and historical evidence.

## Frozen gates

- Phase 446 authenticates the paired Phase 424 Room and 425 Kitchen results, their original scripts and approved order, the Phase 412 and 413 jobs, prior seeds, checkpoints and preview frames. Run CPU negative tests for a dropped axis, incorrect route, malformed allocator series, altered trace and memory windows. No GPU work in this phase.
- Phase 447 uses Kitchen seed 20402, 4096 initial rows, 255 training cameras at 640 × 480. Use two independent groups AB and BA. Each has two fresh, separately admitted 600-step processes. Check all four prefix captures at 119, full endpoint bytes, decoded headers and 19 tensor fields, exposure, directional activity, backward and pullback traces, five edits, sampler wraps, selected signed loss, RGB and gradients against Phase 376 controls and across arms. On each step require one subgroup tile call, both five-lane forward axes and, only in B, ordered three-lane vertical and horizontal adjoint calls.
- Reuse the Phase 412 instrumented training clock, including first dispatch, dispatch observation, per-step allocator sampling and periodic host checks. Exclude setup and one symmetric prefix capture and hash pause per full arm. Require exactness, median paired B/A ≤0.98, max/min pair ratio ≤1.10 and each arm's training time max/min ≤1.15. Report any spread or cost miss. Do not rerun completed groups to select timings.
- Phase 448 requires exact full arms and uses B from the authenticated Phase 376 step-119 checkpoint through 600 followed by a separately admitted corrected training-camera preview. Check all suffix identities, overlapping signed samples and complete endpoint, float frame, decoded RGB and PNG. Phase 449 reuses the Phase 413 Room protocol with B, continuous through step 241 then cold from the Phase 388 step-117 checkpoint to 241 followed by its own corrected preview. Verify both edits, traces and controls including Phase 390. These groups provide no additional timing claims.
- Phase 450 rereads all four groups and compares active, cache, their simultaneous sum, allocator peak and process RSS high water marks in bytes. Report maxima and the median, minimum and maximum paired step deltas per consecutive 60-update window starting at the first matched update. Include partial final windows and compare cold and uninterrupted B on the overlapping suffix separately. Peak counters and RSS reflect process history. No peak attribution to a particular operation.
- Preserve a full ordered history of prior receipts. Each group requires authenticated prior workers, telemetry, endpoint or PNG bytes, resource policy, identical source and dependency inventories. An interrupted group is incomplete. Retain all attempts, never combine partial groups and never resume a worker. Require Phase 412 scoped legacy detection, one machine-wide inherited GPU lease, two consecutive readings ≤15% at least two seconds apart per worker, ≥20% free memory, clean thermal status, four-second settling, 6 GiB cache, 13 GiB active plus cache, two-million interaction and replay limits and 240-second CLI timeout. Monitor outside optimizer calls every 20 steps and at boundaries. Stop on instability, failed exactness or resource violation. No raw, development or final image reads. No installed, release or quality claim.

## Reproduction

Use the Phase 417 pinned interpreter and M4 environment from Phases/active. Preserve all paths privately. Run the CPU binding before any native group. Run each subsequent preflight with the complete ordered prior list and obtain independent review, source freeze and lead clearance before its separate native command.

~~~sh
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
export PHASE380_ROOM_FIXTURE="$p/phase380-fresh-directional-room-20261209-181200"
export PHASE385_PHASE380_REPORT="$p/phase380-directional-room-restart-20261209-181617.json"
export PHASE384_P383_REPORT="$p/phase383-projection-20261211-081114.json"
export PHASE389_P388_REPORT="$p/phase388-loss-restart-20261211-093717-retry.json"
export PHASE405_P390_REPORT="$p/phase390-installed-compact-20261211-101429.json"
export PHASE413_P412_REPORT="$p/phase412-kitchen-20261214-083443.json"
export PHASE446_P424_REPORT="$p/phase424-room-20261214-092523.json"
export PHASE446_P425_REPORT="$p/phase425-kitchen-20261214-092523.json"
runner="$d/run_phase446_adjoint_campaign.py"
run_id="$(date -u +%Y%m%d-%H%M%S)"
python -B "$runner" --group bind --cpu-preflight --out "$p/phase446-bind-$run_id.json"
group=ab
phase=447
set --
# ba, phase 447 uses set -- --prior "$ab_sha" "$ab"
# cold, phase 448 appends --prior "$ba_sha" "$ba"
# room, phase 449 appends --prior "$cold_sha" "$cold"
id="phase$phase-$group-$(date -u +%Y%m%d-%H%M%S)"
python -B "$runner" --group "$group" "$@" --cpu-preflight --out "$p/$id-cpu.json"
python -B "$runner" --group "$group" "$@" --attest-m4 --out "$p/$id.json"
~~~

Only after all four reviewed groups, use the verified report names and digests for the CPU readback.

~~~sh
python -B "$runner" --group memory --cpu-preflight --prior "$ab_sha" "$ab" --prior "$ba_sha" "$ba" \
  --prior "$cold_sha" "$cold" --prior "$room_sha" "$room" --out "$p/phase450-memory-$(date -u +%Y%m%d-%H%M%S).json"
~~~

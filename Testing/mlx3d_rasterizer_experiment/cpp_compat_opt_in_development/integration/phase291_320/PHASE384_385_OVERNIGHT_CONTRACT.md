# Phases 384–385 · v4 training profile and installed Room smoke

Frozen control is directional v4 on the Phase 383 source tree, with the selected SH0 objective, ordinary Adam and population policy. Phase 383 established exact restart and rejected adopting projection reuse on the two-scene cost gate. The goal here is to identify a larger performance target and exercise one pinned installed workflow on the M4. Source and evidence checkpoint `fa86424915b9c5f96beff01a82bd4fb0ebdfc44c`.

## Phase 384 · Full-step profile

Use the Phase 383 authenticated prepared Kitchen active `train-0049` and ordinary `train-0000` states. Each trial restores or constructs its pre-step state outside the stopwatch. Warm twice and measure at least twelve genuine v4 updates per state. The full-step timer includes explicit synchronization of outputs and optimizer/bookkeeping state. Check finite exact loss, RGB, all five gradients and checkpoint state against the authenticated Phase 383 control evidence. Capture separate diagnostic timings for forward projection, tile plan, raster forward and raster backward, detached loss plus image VJP, and the group of five Adam calls where observable. The separately fenced stages change execution and may overlap. Their sum has no complete-step interpretation.

Run the counterpart Room profile on `train-0138` and `train-0168` if the installed smoke completes and the same category leads both Kitchen cases, its median is at least 10% of each corresponding uninstrumented complete-step median, and its p90/median is at most 1.30 in both cases. If loss leads, require a byte-identical detached image cotangent relative to the actual training step. Use the ranking as a diagnostic hypothesis. Wider performance, time to quality, and integration require their own gates.

## Phase 385 · Installed Room smoke

Use the pinned Phase 371 wheel and isolated installation recipe. Verify installed module origin and the frozen prepared Room fixture. Cold-load the authenticated Phase 383 candidate prefix at step 237 into the installed unmodified v4 route. Observe directional update 238 on `train-0134` with three selected rows, three interactions, and 7,518 replay visits. Require the subsequent ordinary steps and the original nonempty population edit at 240 (87 cloned, 41 split, 128 pruned).

Verify complete step-241 checkpoint bytes, the header and all 19 decoded tensors against the existing unmodified v4 endpoint. Export the model with the installed PLY utility and compare all five decoded SH0 parameter arrays. Render the fixed `train-0138` camera via the installed corrected preview renderer and require original frame, PNG and decoded RGB identities. Admit the native training and preview processes in distinct serial worker slots. This is a single M4 installation, fixture and camera.

## Resource limits and reproduction

Run each native worker through the machine-wide lease with two readings at or below 15% separated by at least two seconds, 20% free memory, existing four-second settling and bounded admission retries, 6 GiB MLX cache, 13 GiB observed live-plus-cache and the existing two-million interaction and replay limits. All targets, logs, checkpoints, wheel bytes and exported models stay private. Publish source hashes, exactness and timing results, and admission evidence.

From `Phases/active` using the pinned `splat_apple` CPython 3.13 environment:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export KITCHEN_PHASE369_PREPARED="$p/phase369-fresh-directional-kitchen-20261209-173744"
export PHASE380_ROOM_FIXTURE="$p/phase380-fresh-directional-room-20261209-181200"
export PHASE384_P383_REPORT="$p/phase383-projection-20261211-081114.json"
run_id="$(date -u +%Y%m%d-%H%M%S)"
umask 077
python "$d/run_phase384_385_overnight.py" --cpu-preflight --out "$p/phase384-385-cpu-$run_id.json"
python "$d/run_phase384_385_overnight.py" --queue --attest-m4 --out "$p/phase384-385-overnight-$run_id.json"
```

The queue keeps a distinct report for each admission attempt and records a conditional Room deferral explicitly. The source supervisor also accepts `--stage 384 --scene kitchen`, `--stage 384 --scene room`, or `--stage 385` with `--attest-m4` and a fresh `--out`.

[Phase 383 evidence](PHASE383_PROJECTION_QUALIFICATION_RESULTS.md) · [Phase 380 Room reference](PHASE380_DIRECTIONAL_ROOM_RESTART_RESULTS.md) · [Phase 371 installed v4](PHASE371_INSTALLED_DIRECTIONAL_RESULTS.md)

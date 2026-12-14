# Phases 436–440 · Installed renderer endurance and ordering

Keep the [Phase 390 compact wheel](PHASE390_INSTALLED_COMPACT_LOSS_RESULTS.md), corrected renderer and original 4,096-row models unchanged. Reuse only the [Phase 394 training-camera fixtures](PHASE394_RENDERER_COVERAGE_CONTRACT.md), including the four selected for [Phase 400](PHASE400_RENDERER_SOAK_CONTRACT.md). Access prepared geometry, training checkpoint parameters, prior rendered previews and verification artifacts only. Keep descriptors, PNG files and logs private. Read no packed targets, source photographs, development or final images. No training, model or release change.

## 436 · Authenticate retained controls on CPU

Verify installed wheel hash, Phase 394 and 400 manifests, dependencies, source hashes, workers, isolated origins, logs, child stdout and supervisor matrices. Rebuild all eight descriptors from authenticated checkpoints and geometry. Compare source and installed float32 RGB hashes, decoded RGB hashes, published PNG bytes, interaction counts, positive finite durations and resource observations for eight source renders, 264 installed renders and 1,024 earlier soak frames. Check the original padded interaction headroom and original four-case ordering. Reject controlled changes to frame and decoded hashes, the interaction cap, cache cap, live-plus-cache cap and elapsed time. Count rendered previews separately from source image access. This phase does not run MLX.

## 437–439 · Three fresh installed consumers

Each phase requires independent admission and a fresh 4,096-frame worker. Authenticate the complete preceding receipt chain and pin each digest in the worker identity. Compare every frame to its Phase 394 float32 and decoded hashes and interaction count. Publish each first PNG and independently verify its file digest, RGB dimensions, decode and receipt. Preserve every timing and allocator sample, including first frames. Use the same authenticated CPU fields for each model throughout a worker. Call the public corrected preview on every frame. Keep hashing, PNG publication and host probes outside the renderer time. The complete CLI wall includes them.

| Phase | Schedule | Per-case frames | Scene switches |
| --- | --- | ---: | ---: |
| 437 | Repeat Kitchen 0, Room 0, Kitchen 3, Room 3 | 1,024 | 4,095 |
| 438 | For each case 0–3 in order, alternate Kitchen and Room, then repeat the eight | 512 | 4,095 |
| 439 | Repeat Kitchen 0–3 for 2,048 frames, then Room 0–3 for 2,048 | 512 | 1 |

Use the existing shared serial lease, scoped Phase 412 admission, 15% GPU ceiling with two confirmations at least two seconds apart, 20% free-memory floor, clean thermal and power checks, known concurrent GPU worker exclusions and four-second settling. The isolated process uses the pinned Phase 415 host probe every 128 frames including both boundaries, 33 samples per run. Verify installed sources, empty external consumer directory, isolated imports, no checkout leakage, inherited lease and 240-second CLI timeout. Limit interactions to two million per frame, cache to 6 GiB and observed active plus cache to 13 GiB at each render and the process boundaries. Abort and retain any failed attempt. Busy admission is incomplete. Do not concatenate partial schedules, skip slow frames or repeat completed runs to obtain more favorable timings.

## 440 · CPU drift diagnostics

Authenticate all prior receipts again and replay the validated frame schedule directly from each child stdout. Group each case by its own repeat index. Report the first render separately, then summarize consecutive windows of 128 observations with the first window excluding the cold sample. This yields 127 initial warm observations, then 128 per window. Report per-window warm p50 and inclusive linearly interpolated p95 in milliseconds, median active, cache and live-plus-cache bytes, and maximum live-plus-cache bytes. For each metric report the last-minus-first change, last/first ratio if defined, median of pairwise slopes per window and whether every successive window increased strictly. Keep warm timing shifts and sampled memory trends descriptive. This single-run design cannot establish a causal cache effect or an unbounded stability guarantee.

## Reproduction

Use the pinned Phase 400 Apple M4 environment and current approved Python. Run from Phases/active with the original artifact tree. PHASE400_RESULTS and PHASE390_WHEEL support relocation with exact hashes. Freeze and review sources before running. Require independent evidence review, fresh preflight and lead clearance for each native launch. The control arguments specify reviewed SHA-256 and private path in phase order.

~~~sh
umask 077
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
id="$(date -u +%Y%m%d-%H%M%S)"
python -B "$d/phase436_renderer_controls.py" --out "$p/phase436-controls-$id.json"
set -- --control "$sha436" "$report436"
phase=437
python -B "$d/run_phase437_renderer_series.py" --phase "$phase" "$@" --cpu-preflight --out "$p/phase$phase-renderer-cpu-$id.json"
python -B "$d/run_phase437_renderer_series.py" --phase "$phase" "$@" --attest-m4 --out "$p/phase$phase-renderer-$id.json"
~~~

For each subsequent phase append its predecessor using `set -- "$@" --control "$sha" "$report"`. Repeat both renderer commands for 438 and 439 with fresh IDs. After all four receipts have been verified and appended run the following CPU analysis.

~~~sh
python -B "$d/analyze_phase440_renderer_drift.py" "$@" --out "$p/phase440-renderer-drift-$id.json"
~~~

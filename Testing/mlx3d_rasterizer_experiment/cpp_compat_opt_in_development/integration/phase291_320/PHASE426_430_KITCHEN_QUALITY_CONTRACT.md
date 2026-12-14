# Phases 426–430 · Kitchen time to authenticated development quality

## 426 · Retained numerical oracle

Use the two [Phase 392](PHASE392_KITCHEN_TIME_TO_QUALITY_CONTRACT.md) and [Phase 393](PHASE393_KITCHEN_SECOND_SEED_CONTRACT.md) trailing archives from the successful fresh training retries. Verify original supervisor, worker, log, manifest, source, dependency and score journal identities. The score evidence covers the same separately prepared 12-view development companion and corrected renderer. No development, source or final images are opened by the new qualification. Preserve the 12 Kitchen and 41 Room final roles. Keep scores, logs, snapshots and manifests private.

Authenticate the five initial arrays and one retained complete compact archive per seed at steps 60 through 600 by 60. Verify the other arms' signed grid identities in their frozen receipts. Bind 11 score IDs per seed to the original ordered 12 per-view records, retaining the stored float-frame values, MSE-to-PSNR floor 1e-10 and unweighted arithmetic means. Require exact historical arithmetic and crossing replay. Reject step-order, digest, missing-view, MSE and mean mutations. No historical elapsed time enters the new decisions.

| Seed | Training SHA-256 | Scoring SHA-256 |
| --- | --- | --- |
| 20402 | a5d20273063947347bd107387c3c2b3ab65acba985893eadea26aeb5abab7ea1 | df1203456b52d42b4a37f0c28b3cce9c8a7595a940f89e77426887c1a859dc01 |
| 20403 | e768794adbdc78ffe3e6248f674846abea94b60f91c074a2f5bdd16a825c5d37 | 031265497a5d353d1b681aa3e76be445774860324db6e21c8a5ad73ce62abaeb |

## 427 and 428 · Fresh paired clocks

Run the checkout implementations with the Phase 401 subgroup tile route in both arms. A uses the Phase 387 compact filter and B uses the exact Phase 409 fixed forward filter with the same compact pullback. Pin the accepted Phase 412 implementation and verify actual kernel dispatch on each step. No later candidate enters either arm. Run seed 20402 first and seed 20403 separately. For each seed obtain three new complete pairs in compact/fixed, fixed/compact, compact/fixed order. Each arm performs 600 continuous steps with no resume, the same 255 training cameras at 640 × 480, 4096 starting rows, the seed's exact initialization, order, optimizer and edits. Each fresh process receives training inputs only. Route provisioning counts once, including lazy subgroup setup during the first step. The logical clock includes initialization and complete synchronized training through the grid point. Pause it for checkpoint capture and synchronous periodic host probes only. Include allocator sampling and dispatch instrumentation in both arms. Retain excluded durations and separate whole CLI wall times. These pauses may affect scheduling and caching.

Demand the original bitwise whole checkpoints, decoded headers, all 19 tensors and saved step identities at all ten checkpoints. Require precise exposure and edit traces, directional activity, pullbacks, last loss and endpoint frame. Reject mismatches without looking up substitute scores. The development scores are inherited by exact identity. This is a training-clock qualification on previously scored states. No new rendering of development targets or new quality measurement is implied.

Use the original threshold per seed (initial PSNR +3.0103 dB and SSIM at least initial SSIM). First observed crossing must be step 240 in all six arms. No interpolation. Require median paired fixed/compact first-crossing ratio ≤0.98, ratio max/min ≤1.10 and each arm's first-crossing and full training time max/min ≤1.15. Missed crossings and excess spread are inconclusive. Exactness failures and mismatched crossings fail. A larger valid median misses cost. Report both seeds separately. A completed supervisor status alone cannot establish cost acceptance. Read the third pair's matrix.quality and retain common-budget outcomes even if unfavorable.

Each pair has exactly two newly admitted workers. If interrupted, retain the attempt and repeat the incomplete pair under a new output path, never combining its partial arms. Advance with the same series ID and the ordered, independently authenticated prior complete pair receipts. Verify all prior markers, receipts, clock rows, sources, dependency inventories and checkpoint bytes before continuing. No resumption of a worker or substitution from another series. Do not retry completed pairs to improve timing.

Use the pinned M4 CPython 3.13.15 environment and exact MLX/MLX-Metal 0.32.4 dependencies. Keep one inherited machine-wide GPU lease and the scoped Phase 412 GPU worker checks. Unrelated background processes are allowed. Require two successive readings ≤15% at least two seconds apart, ≥20% free memory, clean thermal checks, bounded admission, four seconds settling per worker, host probes every 20 updates, per-update allocator checks, 6 GiB cache, 13 GiB observed active plus cache and two-million interaction and replay bounds. Each actual training CLI has a 240-second timeout. Stop on resource or numerical failure. Treat contention as incomplete. Retain original failures, logs and checksums. Source freeze, independent review and lead queue clearance precede native execution.

## 429 and 430 · CPU diagnostics

Verify both ordered chains of three complete pairs again. Phase 429 reports the most recent available grid observation in each arm at 25%, 50%, 75% and 100% of each pair's shorter endpoint timestamp. Preserve missing early observations and report actual steps and fixed-minus-compact PSNR and SSIM. Phase 430 evaluates PSNR gains of 2.5103, 3.0103 and 3.5103 dB using all views and each single-view omission, recomputing the initial PSNR and SSIM floors per subset. Report crossing steps and paired ratios or right censoring at 600. These correlated diagnostic subsets do not redefine the primary threshold or yield independent replications.

## Reproduction

From Phases/active, use fresh private files and the original retained result tree. The prior arguments use actual reviewed SHA-256 values and paths, in order. Run each native pair only after independent preflight review and admission clearance.

~~~sh
umask 077
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
series="quality-$(date -u +%Y%m%d-%H%M%S)"
python -B "$d/phase426_kitchen_oracle.py" --out "$p/phase426-$series.json"
seed=20402
pair=1
set --
# For pair 2 use set -- --prior "$sha1" "$report1"
# For pair 3 use set -- --prior "$sha1" "$report1" --prior "$sha2" "$report2"
id="$series-$seed-p$pair-$(date -u +%Y%m%d-%H%M%S)"
python -B "$d/run_phase427_paired_quality.py" --seed "$seed" --series "$series" --pair "$pair" "$@" --cpu-preflight --out "$p/$id-cpu.json"
python -B "$d/run_phase427_paired_quality.py" --seed "$seed" --series "$series" --pair "$pair" "$@" --attest-m4 --out "$p/$id.json"
~~~

Repeat pairs 2 and 3 with the indicated prior arguments. Repeat the sequence for seed 20403 in the same series. Store each verified pair's supervisor hash and path in the corresponding variables below, a1–a3 for 20402 and b1–b3 for 20403.

~~~sh
for phase in 429 430; do
  python -B "$d/analyze_phase429_quality.py" --series "$series" --phase "$phase" \
    --first "$a1_sha" "$a1" --first "$a2_sha" "$a2" --first "$a3_sha" "$a3" \
    --second "$b1_sha" "$b1" --second "$b2_sha" "$b2" --second "$b3_sha" "$b3" \
    --out "$p/phase$phase-$series.json"
done
~~~

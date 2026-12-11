# Phase 403 · Sustained Kitchen tile liveness and cold recovery

Qualify the exact Phase 401 tile shader over the existing prepared seed-20402 Kitchen trajectory. Phase 401 passed both fixed Kitchen states. This experiment changes only the tile partials kernel on the candidate route. Both arms run the same Phase 387 compact loss, original factors, ordered reduction, optimizer, sampler and training-only streamed target store. Keep the route experimental. Record the separate Phase 402 Room disposition before seeking native admission for this Kitchen campaign.

## Matrix and gates

- Use six distinct admitted workers and fresh CLI children. Run two 600-step pairs in compact/tiles then tiles/compact order. The fifth starts a tile worker from the independently authenticated Phase 376 control checkpoint at step 119 and continues to 600. A sixth worker invokes the unchanged public prepared-preview CLI after verifying its own inherited lease and setting the 6 GiB cache limit. Record system and allocator checks before and after rendering. Compare public float32 RGB, PNG bytes and decoded RGB against the archived Phase 376 cold preview. Use the same pinned training camera.
- At step 119, each full arm saves an independent checkpoint and records its SHA. Exclude that one prefix serialization and hash from the logical training clock on both routes. Require the whole prefix envelope and its 19 fields to match the authenticated independent Phase 376 prefix used by the resumed worker. Likewise require the whole endpoint checkpoint, all 19 fields and preview descriptor bytes against Phase 376, per-step camera exposures and worklist counts, all five real edits, both sampler wraps at steps 256 and 511, and exact directional traces. Compare selected loss, RGB and five-gradient signatures around the cold boundary, edits, wraps and endpoint across all four full arms, and match the overlapping signed samples from the cold suffix. This is selected step evidence and does not archive the model at every step.
- The paired performance clock is the literal CLI training interval with the one prefix capture pause. It includes symmetric per-step trace counters, selected output signatures and periodic allocator samples. Separate setup measures callable and filter preparation only. First-dispatch work, including any kernel compilation during the CLI updates, remains inside the training clock for both arms. Whole-process wall time and the unpaired suffix and preview remain outside the paired comparison. Use the Phase 389 limits: median paired tiles/compact at most 0.98, ratio spread at most 1.10 and per-arm spread at most 1.15. Inexact or jitter-gated evidence blocks a cost pass. The 600-step cap, schedule and existing release envelope stay fixed.
- Retain one machine-wide worker at a time and the 15% cap with a two-reading admission rule, 20% minimum free system memory, 6 GiB cache and 13 GiB active-plus-cache limit, and unchanged two-million interaction/replay caps. Exclude raw source, development and final pixels. Protect all private artifacts.

## Reproduction

Run from `Phases/active` with the pinned `splat_apple` environment.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE376_INPUT_ROOT="$p"
export PHASE376_DESCRIPTOR="$p/phase376-directional-full-budget-fixture-20261209-180126/descriptor.json"
export PHASE389_P376_REPORT="$p/phase376-directional-full-budget-20261209-180332.json"
export PHASE388_P387_REPORT="$p/phase387-three-lane-20261211-093000.json"
export PHASE403_P401_REPORT="$p/phase401-kitchen-20261211-225238.json"
run_id="$(date -u +%Y%m%d-%H%M%S)"
umask 077
python -B "$d/run_phase403_kitchen_sustained_tiles.py" --cpu-preflight --out "$p/phase403-cpu-$run_id.json"
python -B "$d/run_phase403_kitchen_sustained_tiles.py" --attest-m4 --out "$p/phase403-kitchen-$run_id.json"
```

[Phase 376 full-budget recovery](PHASE376_DIRECTIONAL_FULL_BUDGET_CONTRACT.md) · [Phase 401 tile contract](PHASE401_KITCHEN_SUBGROUP_LIVENESS_CONTRACT.md)

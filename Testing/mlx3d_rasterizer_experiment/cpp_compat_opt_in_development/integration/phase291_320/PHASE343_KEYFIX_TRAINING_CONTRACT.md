# Saturated tile keys in the deterministic SH0 research trainer

The additive `deterministic-sh0-keyfix-v2` core uses the Phase 322 tile planner to produce one ID list and one offset list for both the forward image and its custom VJP. It calls the frozen Phase 321 forward kernel, shape-factor, tile and fixed-order reduction kernels, clamped-inverse fallback and practical population policy. A bounded projection check rejects nonfinite geometry and depths, nonfinite depth span and extents that exceed the tile coordinate conversion. The two-million interaction ceiling applies. The selected trainer and prepared workflow keep their existing sources.

A new core session requires `deterministic-sh0-keyfix-v2:<descriptor SHA-256>`. An authenticated corrected checkpoint and its descriptor bind both session construction and loading. The codec format, all 19 tensors, stable IDs, ancestry, RNG, optimizer and schedule are shared with the existing v2 population codec. A bare legacy descriptor digest and a corrected-backend identity are distinct. Applications exposing this backend must authenticate the training descriptor and reject mismatches between its schema version and backend before session creation. No public CLI or migration is part of this pilot.

## Physical acceptance

Three synthetic 32 × 16 actual world-space fixtures exercise ordinary order, even-tile spill and odd-tile wrap. The CPU float64 reference derives and checks the projected footprints and uses explicit independently enumerated sorted IDs [1, 0]. The even case places one differently colored Gaussian per tile. The odd case overlaps near and far colored Gaussians in the right tile. All five parameter fields must have a nontrivial finite-difference VJP for a fixed signed upstream. Halving the central-difference step from 1e-5 must agree at 2e-7 absolute plus 2e-4 relative. Require corrected RGB within 2e-6 absolute plus 2e-6 relative and gradients within the original Phase 321 signed VJP tolerances, 2e-5 absolute plus 2e-3 relative. Ordinary legacy and corrected RGB and every gradient field must be bitwise identical. Both affected raw planner lists must differ and the resulting legacy maximum RGB differences must exceed 1e-4. Two independent corrected forward/backward evaluations must be bitwise identical for every fixture. Save the actual native RGB, gradients, lists and signed upstream in a small authenticated per-fixture capture for independent readback.

The same serial worker performs 119 real updates from the spill fixture, saves the actual v2 checkpoint, and compares two additional steps in the live and independently restored sessions under the two-view seeded target sequence. Require an actual nonempty scheduled edit at step 120, legacy and corrected membership differences before training and immediately before that edit, identical edit event/lineage/RNG, sampler, loss, RGB and all five gradients, exact final checkpoint bytes and authenticated reads at steps 120 and 121. Require the corrected class to reject the unqualified (bare) checkpoint identity. A same-process fork measures bounded core continuation only. A public cross-process restart and reconstruction benefit require later tests. No dataset or held-out image is used. The harness completion status can be successful with a rejected numerical candidate; use the recorded numerical verdict.

From the active checkout with the pinned interpreter, choose a new evidence path:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python "$d/run_phase343_keyfix_training.py" --cpu-preflight --out "results/phase291-320/phase343-preflight-$(date +%Y%m%d-%H%M%S).json"
python "$d/run_phase343_keyfix_training.py" --attest-m4 --out "results/phase291-320/phase343-keyfix-training-$(date +%Y%m%d-%H%M%S).json"
```

The physical run uses the inherited exclusive lease, two consecutive readings at or below 15% at least two seconds apart and the existing free-memory, cache, live-plus-cache, thermal and interaction guards. The entire fixture and warm training step are small and synthetic. Timing is diagnostic only.

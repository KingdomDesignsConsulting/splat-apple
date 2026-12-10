# Full-budget recovery for the directional trainer

This campaign follows the authenticated P369 restart and P375 integrated numerical passes. It uses the same version-4 production path for two trajectories on the original 255-view Phase 341 Kitchen stream. Its goals are full-budget recovery and observing how often the directional update runs. It measures no v3 trajectory, matched speed or reconstruction change.

## Frozen input

- The original prepared storage manifest SHA-256 is `058ee0ed729c53efb467ffa0e2eafc35dce89f208d0984edde3a9123c8718f53`.
- The Phase 345 sibling descriptor supplies the exact normalized initialization, 255 train-role views, original sampler order, 640 × 480 size, and seed 20402. Canonical bytes with only version/backend changed to 4 and `deterministic-sh0-directional-mean-v3` have SHA-256 `64eb50a790001b7ff89a0938ddbe3540e332ec8bd60b341538b8d70c7bb30b49`.
- The literal CPU preflight verified all prepared target frames, fresh step 0, and rejection of the authenticated corrected-v3 checkpoint by the v4 identity. Raw JPEG files, held-out views and target repackaging are outside the workflow.

## Serial queue

| Admitted worker | Training segment |
| --- | --- |
| Observed public-function reference | 0 → 600 |
| Literal prefix | 0 → 119 |
| Literal resume | 119 → 239 |
| Literal resume | 239 → 255 |
| Literal resume | 255 → 510 |
| Literal resume | 510 → 600 |
| Literal corrected preview | 600 |

Each worker launches one independent leased child for its GPU workload. Use the inherited 15% two-reading admission, existing resource and thermal guards, 2,000,000 interaction and directional tile-visit bounds, and a 240-second deadline for each GPU child. Before each resume independently authenticate the prior admitted output, model bytes, report and preview descriptor. New training outputs use distinct paths.

Require exact `sampler_order[(step-1)%255]` exposure for absolute updates 1 through 600, wrap updates 256 and 511, and five nonempty scheduled edit records at 120, 240, 360, 480 and 600. Match the split and uninterrupted event lists, whole checkpoint bytes, all 19 tensors, optimizer, lineage, RNG, endpoint preview descriptor and float32 preview digest. Decode the literal public corrected PNG at train-0090. On its authenticated step-600 input, a separate CPU refusal must leave step 601 unpublished and the input model intact. Preserve any failed campaign artifacts.

The observed reference invokes the public training function. Its test-owned subclass identifies the current absolute update. The observer records sizes from the already host-materialized production worklist and returns the exact same tuple to the directional implementation. It measures activated steps, actual sampled indices, selected rows, interactions and tile visits. No additional native arrays are read or edited. The six literal children provide the independent byte-parity comparison. A zero-active count is reportable and would measure ordinary execution over this horizon.

## Reproduce

Run these commands from the exact active source with the private inputs already present. The descriptor is a new file and the result name is fresh. Execute the native command only through the serial GPU queue.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
export PHASE376_INPUT_ROOT="$PWD/results/phase291-320"
export PHASE376_DESCRIPTOR="$PHASE376_INPUT_ROOT/phase376-directional-full-budget.json"
py=/opt/homebrew/Caskroom/miniconda/base/envs/splat_apple/bin/python
"$py" "$d/run_phase376_directional_full_budget.py" --prepare-descriptor --out "$PHASE376_DESCRIPTOR"
"$py" "$d/run_phase376_directional_full_budget.py" --cpu-preflight --out "$PHASE376_INPUT_ROOT/phase376-directional-preflight-$(date +%Y%m%d-%H%M%S).json"
"$py" "$d/run_phase376_directional_full_budget.py" --attest-m4 --out "$PHASE376_INPUT_ROOT/phase376-directional-full-budget-$(date +%Y%m%d-%H%M%S).json"
```

[Frozen CPU receipt](phase376_directional_cpu_preflight.json) · [Directional restart](PHASE369_DIRECTIONAL_RESTART_RESULTS.md) · [Integrated derivative contract](PHASE375_INTEGRATED_DIRECTIONAL_VJP_CONTRACT.md)

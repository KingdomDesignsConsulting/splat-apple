# Phase 170 final forward-renderer release decision

**Retain the exact Phase 155 opt-in at `c9e7c1a`.** The original `0063302` remains conditionally ready for Mac mini M4 source-checkout forward rendering. Experimental Phase 155 is qualified for documented opt-in use. Dense QHD remains a measured limitation. Rank8 is excluded. The local package disposition is **Qualified for local forward-only installation on the tested M4**. Production integration remains conditional, default promotion is not recommended and broader release has unverified hardware and workload coverage. PR #1 remains draft and unmerged.

Fresh evidence: 36 workers, 0 reused campaign checkpoints, 232 recorded paired RGB checks, maximum admitted GPU 30%, minimum admitted free memory 57%. Retained source-identical checks cover 65 API contracts, five native dispatch boundaries, loader/legacy integrity and the prior stable-sort experiment's 396 fixtures. The installed smoke path and real-scene matrix are separate fresh evidence.

Source digests: Phase 155 `313ce51b43a0eb41bc50e4931d8ba1b7ce517f1372f3fea9b526c26e9f8bd7dd`, host adapter `2554ff81b3ae12a40a1b7cc07b6cb79769dc0c4036216cf3bf6e8e91ada6425e`, protected Fast `56a2b0351f05eede765098267e2f9e114f40916136bcdd71a5fd4bbb91e31710`. Pinned disposable stack uses MLX/MLX-Metal 0.32.4, MLX3D 0.3.0 and NumPy 2.4.2. Local qualification ran on macOS 26.7.3 and Python 3.13.15.

## Performance dispositions

- Small and Full HD synthetic: retained qualification applies within its measured bounds. The eligible moderate Full HD sort and guarded small replacement keep their established workload-specific gains.
- Sparse and moderate QHD: timing remains workload-dependent. No blanket nonregression claim.
- Dense QHD: regression after the documented predecessor and retained lifecycle. Use the original qualified renderer as the available fallback, where applicable.
- Bonsai and Fern: parity established at four resolutions. Two registered-view blocks show absolute, paired, and tail timing in Phase 166.
- Sustained and scalable operation: 180.1 s in one bounded sequence. The largest validated synthetic points were 1M at QHD and 2M at Full HD under the stated footprints. No 4K, general hardware, concurrent renderer or training support established.

## Next architectural roadmap

1. Instrument projected duplicate count, sorting and allocator lifetimes on calibrated real-scene camera transitions. Dense QHD should be attributable before expanding the experimental default scope.
2. Add a bounded scene and duplicate budget with application-level telemetry. Develop view culling and a replay protocol before adding hierarchical LOD or streaming. The observed scale envelope makes those mechanisms more valuable than expanding rank8 eligibility.
3. Qualify application integration and packaging on additional Apple Silicon configurations once rendering behavior and distribution ownership are clear.
4. Investigate independent concurrent instances after resource ownership and memory budgets are measured. Separate Swift/mobile integration and differentiable rendering into later efforts with their own correctness and memory contracts.

[Checkpoint evidence and checksum index](qualification_evidence/phase164_170/).

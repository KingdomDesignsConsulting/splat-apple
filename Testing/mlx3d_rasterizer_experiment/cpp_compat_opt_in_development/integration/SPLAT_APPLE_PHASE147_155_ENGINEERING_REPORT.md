# Splat-Apple Phases 147–155 engineering report

Phase 147 passed using the nine retained Phase 146 checkpoints. Fresh integration passed all 65 API contracts, five dispatch boundaries, and 124 bitwise transition pairs. The experimental renderer combines host camera validation with the bounded Full HD specialized route and transaction-safe reserve reset. Automatic active sizing and new masking/sorting kernels were excluded. Phase 155: **PASS**.

| Phase | Decision |
|---|---|
| 147 | [Boundary audit](PHASE147_BOUNDARY_DECISION.md) |
| 148 | [Reserve generalization](PHASE148_RESERVE_GENERALIZATION.md) |
| 149 | [Independent candidates](PHASE149_INDEPENDENT_OPTIMIZATION_REVIEW.md) |
| 150 | [Fresh integration matrix](PHASE150_INTEGRATED_CANDIDATE.md) |
| 151 | [Experimental package architecture](PHASE151_PRODUCTION_INTEGRATION.md) |
| 152 | [Measured sorting bottlenecks](PHASE152_SORTING_BOTTLENECK_AUDIT.md) |
| 153 | [No additional kernel accepted](PHASE153_SORTING_OPTIMIZATION_DECISION.md) |
| 154 | [Adaptive scheduling and whole-frame comparisons](PHASE154_ADAPTIVE_SCHEDULING_DECISION.md) |
| 155 | [Exact release and experimental scope](PHASE155_FINAL_INTEGRATION_AND_RELEASE_DECISION.md) |

New GPU workers recorded: 27, peak admitted 30%, min free memory 51%. Both accepted GPU readings were limited to 30%, with shared OS locking and sequential workers. The original failed aggregate and corrected CPU derivation are under the Phase 146–147 evidence directory. New report links are in GitHub. The existing M4 release remains conditional; no experimental setting is promoted.

Run from the experimental checkout; use a fresh output and add --resume-from with the latest artifact directory if a prior report stopped incomplete. Set SPLAT_CONDA_EXE if Conda is unavailable on PATH.

```sh
B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
bash "$B/run_phase147_155.sh" integrated --out phase150_integrated_NEW.json
bash "$B/run_phase147_155.sh" profile --out phase154_policy_NEW.json
```

## Measured results and disposition

- Starting point: the exact release adapter at `006330276a6e6737cea22f7bdd2ce5e21c2286e8` was conditionally ready for M4 source-checkout forward rendering.
- Checked 504 paired benchmark renders plus 18 synchronized profile-to-control frames in addition to the 124 fresh transition pairs. All matched bitwise.
- Moderate Full HD integrated warmed delta versus release: -28.149 ms over four independent process blocks, with 4/4 favorable. First-frame median: -54.121 ms. See Phase 154 for absolute scope and fallbacks.
- The clean Phase 146 experiment measured −82.251 ms on the guarded first small frame, with identical peak MLX allocation and roughly 1.5–1.6 MiB extra retained cache. The integrated experiment repeated the favorable lifecycle result under noisier conditions.
- Accepted for experimental use: host-camera validation, bounded scatter512, and transactional reserve reset. No broader scheduling policy or kernel change was justified. Automatic active sizing remains rejected.
- Installation and legacy compatibility use retained, source-matched evidence. The fresh loader and integrated runtime passed against the pinned MLX/MLX-Metal 0.32.4 and MLX3D 0.3.0 runtime. The audit records the new runtime SHA-256 `313ce51b43a0eb41bc50e4931d8ba1b7ce517f1372f3fea9b526c26e9f8bd7dd`.
- The new launcher resolves Conda from `SPLAT_CONDA_EXE`, `CONDA_EXE`, or PATH and defaults to `splat_apple`. Historical scripts describing their original environment remain in the branch.

## Review and archival references

- [Boundary recovery and runtime source](https://github.com/KingdomDesignsConsulting/splat-apple/commit/db7e07a)
- [Integrated runner and source snapshot](https://github.com/KingdomDesignsConsulting/splat-apple/commit/5ad53c3b5235c28fc661cb51754fb342100dfe83)
- [Experimental review branch](https://github.com/KingdomDesignsConsulting/splat-apple/tree/experiment/m4-phase150-integrated)
- Automatic review blocked the Drive upload, citing the prior skip instruction and unverified destination ownership. Supporting files are available in GitHub. [Requested Drive destination](https://drive.google.com/drive/folders/1YjulpBQLJhrW09ge00jLKK3TW2-woqyN)

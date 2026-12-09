# Phase 321 source and package readiness

The isolated source audit found the historical private Phase 259/289 wheel inventory does not include the Phase 321 module. A temporary derived wheel with one added module installed offline into an isolated target directory. Its candidate path resolved to the correct wheel-installed source under Python `-I -S`. The module bytes matched the active candidate. The probe performed discovery and did not execute MLX or instantiate a session. No wheel was distributed. [Package and reduction receipts](phase321_readiness_audit.json)

The CPU reduction indexing test produced exact float32 agreement with an independent original-row-order accumulation across 136 sparse and 136 empty field outputs. The sparse fixture leaves four Gaussian rows absent and includes `[1e20, 1, -1e20, 3]` for one Gaussian and field, whose original-order sum is 3. At the existing size limits the largest pre-cap interaction prefix is 409,600,000, the last valid partial index is 33,999,999, and the last valid gradient-output index is 1,699,999. All fit within signed 32-bit addressing. This test does not establish Metal subgroup scheduling or observed memory. The installed MLX 0.32.4 argsort API guarantees stable equal-key ordering and uint32 result indices. Gaussian-major source slots therefore establish tie order. The separate range defect is tracked in [Phase 322](PHASE322_DEPTH_PACKING_AUDIT.md).

## Integrated evidence required

1. Run the frozen Phase 321 four-worker M4 matrix. Require exact selected RGB on the original states and synthetic fixtures, all five signed-upstream VJPs against the independent oracle, and exact repeated gradient bytes on those fixtures. For the two original step-601 failures and the seed-20404 five-step failure, compare all parameters, moments and discrete state with the existing continuation thresholds. Keep fresh restore-pair evidence and candidate live-versus-restore evidence scoped to their actual starting points.
2. If the first gate passes, test a candidate trained state across a real scheduled population edit. Require exact prune, clone and split IDs, lineage, sampler counters, and checkpoint state. Report reduced numerical agreement and RGB parity separately. Measure candidate and selected full-step times and active/cache peaks over the same input sequence, covering partial tiles and a broad distribution of interaction counts within the cap.
3. Exercise the determinant-floor fallback and Phase 322 depth saturation in separate physical fixtures before combining them. Test actual tile segmentation and affected RGB and arbitrary-signed VJP on the overflow witnesses. Confirm unaffected input fixtures preserve selected RGB and ordering.
4. In a fresh isolated installation on the pinned M4, import the candidate from the installed wheel, inspect the selected/default entry points, run one synthetic signed-gradient check, and save, restore, and continue through the opt-in session. Measure native memory and verify backend isolation before making package or application claims. Fresh paired training and separately frozen evaluation remain prerequisites for reconstruction or camera schedule promotion. The existing final cohort stays a scored baseline record.

From the active checkout with the pinned interpreter:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
PYTHONPATH="$PWD:$d" python "$d/phase291_320/audit_phase321_readiness.py"
```

# Costed fixed-list alpha bound and stable compaction

This study starts from the same two authenticated P368 projected arrays and complete ordered membership lists as P372. It measures the cost of a cheap binary32 filter through the existing forward call. Projection stays fixed in both paths. The original two-million cap charges the full original list, and the candidate uses the existing depth keys and order without replanning. No training, backward or target pixels enter this study.

## Binary32 candidate

Precompute the two completed-square coefficients for each row and a downward guard for each positive coefficient. Use an upward bound on the cross term from the sum of its coefficient magnitudes. Finite conics, bounded offsets, diagonals at least `2⁻³⁰`, and positive guarded coefficients qualify for evaluation. Uncertain rows stay. The per-tile branch conservatively bounds the absolute offsets over actual in-image integer pixels. The nonnegative completed-square lower bound is compared against an upward threshold with a cancellation allowance of `2⁻¹⁸` times the absolute polynomial term sum and an additive `2⁻³²`. Intermediate magnitude limits and additive pads cover the ordinary binary32 arithmetic model used by the CPU feasibility probe.

The row opacity tiers are exact powers of two from 1 to 1/512. The matching upward squared-distance thresholds are 12.5, 11.125, 9.75, 8.375, 7, 5.625, 4.25, 2.875, 1.5 and 0. Each tier's worst ideal alpha is below half the shader cutoff. This avoids an exponential or logarithm in the timed filter. The arithmetic guard remains conditional on the deployed compiler and operation errors. The native acceptance below checks actual omissions against archived native alpha observations.

The stable compaction uses one lane-strided tile mask, an inclusive prefix with a leading zero, a kept-size host read, an exclusive survivor buffer, ordered scatter, and offset gathering from the prefix at the original offsets. A baseline call renders the untouched memberships with the same projected forward shader.

| CPU forecast on exact captured inputs | Kitchen 49 | Room 138 |
| --- | ---: | ---: |
| Proposed omitted interactions | 267,612 | 18,010 |
| Raw interaction fraction | 40.01% | 28.10% |
| Sampled reachable alpha-call fraction | 43.55% | 3.71% |

Every CPU-proposed omission is among the already native-verified P372 slots. The sampled reachable share uses the archived full list, native projected arrays and a CPU early-termination replay. Room's reachable share leaves little expected savings to cover multiple dispatches and variable allocation.

## Native acceptance and timing

Use one isolated M4 worker under the shared 15% dual-read admission gate and current memory, thermal and cache limits. Run Kitchen and Room serially. Warm one baseline and one candidate on each capture. Before timing, require the GPU's actual omitted slots to be a subset of the exact P372 native-certified slots. Check that the emitted IDs and offsets equal the original-order survivor subsequence, retain both active witnesses, and reproduce every P372 forward RGB byte. Refuse a timing verdict for new uncertified omissions or a different image. The retained matrices bind every mask, survivor entry and forward float32 result. Alpha-path validation uses existing P372 diagnostics outside the timed loops.

Measure exactly six pairs per scene, alternating baseline then candidate, followed by candidate then baseline. Materialize shared captured inputs before timing. The baseline timer covers forward dispatch and completed evaluation. The candidate timer includes the new row factors, mask, prefix, the kept-size synchronization and every variable-size allocation, ordered scatter, offset gather, and completed forward evaluation. Checksums and capture I/O happen outside the timed intervals. Verify every completed mask, survivor list and frame against the warmed evidence.

The cost criterion is a median paired candidate/baseline ratio at most 0.95 in **each** capture. Record individual pairs, scene medians, candidate list counts and process resources even if that criterion fails. This is a fixed-input post-planner experiment. Keep this evidence separate from the earlier full-training elapsed gate. A useful result would still require independent precision, backward, scene and resource qualification before any runtime proposal.

[CPU guard feasibility](phase373_cheap_alpha_bound_readback.json) · [Native alpha reference](PHASE372_NATIVE_ALPHA_OMISSION_RESULTS.md) · [Capture authentication](phase373_cpu_preflight.json)

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE373_PHASE368_REPORT="$p/phase368-real-scene-mean-vjp-20261209-173152.json"
export PHASE373_PHASE372_REPORT="$p/phase372-native-alpha-omission-20261209-174314.json"
python "$d/run_phase373_compaction_cost_probe.py" --cpu-preflight --out "$p/phase373-preflight-$(date +%Y%m%d-%H%M%S).json"
python "$d/run_phase373_compaction_cost_probe.py" --attest-m4 --out "$p/phase373-compaction-cost-$(date +%Y%m%d-%H%M%S).json"
```

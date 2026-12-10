# Phase 373 fixed-projection compaction cost

The candidate preserved every float32 RGB byte for both captured inputs. It passed Kitchen's cost threshold and missed Room's, so it failed the frozen requirement of a median paired ratio at most 0.95 in each capture.

| Captured view | Original interactions | Certified omissions used | Original median | Compacted median | Median paired ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kitchen 49 | 668,797 | 267,612 | 5.393 ms | 4.652 ms | 0.86142× |
| Room 138 | 64,085 | 18,010 | 0.997 ms | 1.833 ms | 1.69461× |

Each view used six alternating timed pairs. Paired medians summarize within-pair ratios. The compacted timer included row factors, mask evaluation, prefix, kept-size synchronization, variable allocation, scatter, offset gathering and completed forward evaluation. The baseline used the same prepared projection and measured completed forward evaluation. Timing is scoped to these two captured lists and the pinned M4 environment.

The verified native omissions formed a subset of the original Phase 372 certificates. Both active witnesses and all surviving per-tile order were preserved. The kitchen and room masks omitted 40.01% and 28.10% of raw interactions, respectively. The earlier sampled reachable-alpha estimates for these omissions were 43.55% and 3.71%. Room's smaller reachable share limits work available to offset compaction. The paired timings measure aggregate cost. Reject this candidate as a shared renderer strategy under the two-view threshold.

One shared-lease worker passed both admission readings at 0% GPU utilization. Minimum observed free memory was 61%, peak MLX allocation was 17,327,528 bytes, and maximum observed process RSS was 256,950,272 bytes. The readback verified 41 frozen source files, the lease chronology and both native archives.

[Timing contract](PHASE373_COMPACTION_COST_CONTRACT.md) · [Verified readback](phase373_native_compaction_cost_readback.json)

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
p="$PWD/results/phase291-320"
python "$d/audit_phase373_native_compaction.py" \
  --report "$p/phase373-compaction-cost-20261209-175759.json" \
  --phase368-report "$p/phase368-real-scene-mean-vjp-20261209-173152.json" \
  --phase372-report "$p/phase372-native-alpha-omission-20261209-174314.json" \
  --expected-report-sha d32e607c57881a86799c5e104cce19ae7d64bdb4625986f5a6adf0fed953c2a7 \
  --source-tree 70b5a917753a7d6882430c245da97608f0bdd083 \
  --github-commit eb6532469b161f80c21a129c037ee35423b636db \
  --out "$p/phase373-readback-new.json"
```

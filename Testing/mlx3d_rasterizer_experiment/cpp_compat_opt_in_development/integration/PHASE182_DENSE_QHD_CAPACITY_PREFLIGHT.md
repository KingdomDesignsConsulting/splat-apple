# Phase 182 dense QHD capacity preflight

**PASS for the matched-capacity replay.** Four seed blocks compared the frozen release `0063302`, Phase 155 `c9e7c1a`, and the separate preflight subclass. Every worker retained its allocator cache and rendered the same five moderate QHD predecessor frames. The dense scene then replaced the predecessor through the normal API. No worker cleared the cache or preseeded the target reserve. The control modes retried from inherited reserve and the candidate used native projected counts to grow before expansion.

For attested M4, the candidate gates the preflight to the first eligible frame after replacing a scene, at 2560×1440 with automatic sorting, range and sizing modes and an existing radix-sized reserve. It sums the native geometry counts using a 64-bit accumulator and uses the existing native retry growth formula. The Python guard rejects projected counts or requested headroom outside signed indexing. The timed first frame includes the extra synchronization and computation. Warmed frames keep the existing path.

The observed first-frame traces were one radix4 call for preflight and two for each control in every block. The candidate passed bitwise RGB at matching active duplicates and approximately 68.67–68.74M sorted slots, with all warmed frames using the same native route and capacity. The preflight observation took **6.777 ms** median, spanning 5.885 to 15.903 ms. That time includes materializing the geometry needed to obtain the count.

## Matched timings

| Candidate minus control | First paired Δ ms (range) | First favorable | Warm paired Δ ms (range) | Warm favorable |
|---|---:|---:|---:|---:|
| phase155 | -640.266 (-1282.382 to -440.441) | 4/4 | +15.039 (-73.954 to +148.632) | 1/4 |
| release | -691.513 (-1638.028 to -444.338) | 4/4 | +30.146 (-2.570 to +109.482) | 1/4 |

| Renderer | First dense ms | Warmed ms | Cache at transition GiB | Process peak MLX GiB | Final cache GiB |
|---|---:|---:|---:|---:|---:|
| release | 1763.959 | 850.733 | 3.648 | 4.393 | 6.005 |
| phase155 | 1724.252 | 847.851 | 3.648 | 4.393 | 6.080 |
| preflight | 1072.445 | 855.985 | 3.648 | 4.393 | 5.927 |

First-frame deltas compare independent processes within a seed. Warm deltas are first paired by frame index, then aggregated by seed. Absolute columns are medians of per-block values and cannot be subtracted to reproduce the paired estimates. Cache and peak readings are process-wide allocator observations. The test leaves Metal and driver history alone.

The first-frame timing favors this bounded experiment enough for separate review. The comparison qualifies only the four dense synthetic QHD transition fixtures, with no change to either protected renderer or default. Warmed results are reported separately from the first-frame avoidance. Phase 181 established a cache-sensitive history effect, and this replay does not explain its underlying allocation or driver mechanism. The scoped wrapper has not received wider real-scene or installation qualification.

Audit verified 12 fresh-process checkpoints and 48 bitwise RGB comparisons, with 0 reused workers. The highest admitted GPU reading was 34% and minimum free memory was 61%. Every worker required two consecutive readings at or below 35% at least two seconds apart under the shared GPU lease. Candidate source SHA-256 `4b9e43ebb5ccbec17ede2d0dba3afdebacd298b88a40150664cfaa0df2008443`. Pinned worker dependency digest `c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa`.

## Reproduction

```sh
B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
conda run --no-capture-output -n splat_apple python "$B/run_phase182_capacity_preflight.py" --attest-m4 --out phase182_preflight_NEW.json
python3 "$B/analyze_phase182.py" --report phase182_preflight_NEW.json --out phase182_audit_NEW.json
```

Use a fresh output and `--resume-from` with the preceding artifact directory to recover missing workers. [Machine-readable audit](qualification_evidence/phase182/phase182_audit_1.json).

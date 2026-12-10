# Native alpha verifies two fixed-list omissions

One guarded Apple M4 worker verified the two captured P368 projected lists. The diagnostic called the original projected compositor's `alpha_for` helper at every in-image pixel of 401,146 nominated row-tile interactions. All 102,693,376 proposed pixel visits stayed strictly below `float32(1/255)`. The 4,352 selected witness pixels that served as positive controls all reached the cutoff.

| Case | Proposed interactions | Proposed pixels | Maximum native alpha | Retained witness pixels | Native RGB |
| --- | ---: | ---: | ---: | ---: | --- |
| Kitchen 49 | 382,290 | 97,866,240 | 0.0019607544 | 256 | Byte-exact |
| Room 138 | 18,856 | 4,827,136 | 0.0019537210 | 4,096 | Byte-exact |

The worker rendered each original and survivor list with the unchanged native forward kernel. Static list and archive readback verified exact relative survivor order, original cap accounting, each active witness, output hashes, and every float32 RGB byte. The private archives retain both frames and the actual native alpha maxima and lane counts. No dataset frames or optimizer state were used.

Both GPU admission readings were 0% under the shared 15% ceiling. Minimum sampled free memory was 60%, peak MLX allocation was 15,733,488 bytes, and maximum observed process RSS was 185,565,184 bytes. The native helper probes' dispatch-plus-evaluation took 91.714 ms on Kitchen and 1.290 ms on Room, in fixed execution order. The image-only diagnostics took 8.006/3.058 ms for the original/survivor Kitchen lists and 1.430/1.498 ms for Room. These single-dispatch timings have compilation and ordering asymmetry and omit construction and compaction cost.

The exact native result covers these two fixed lists. Keep the runtime unchanged. A costed native filter would require its own bounded-precision arithmetic check, explicit list construction cost, and separate backward evidence.

[Acceptance contract](PHASE372_NATIVE_ALPHA_OMISSION_CONTRACT.md) · [Independent readback and source hashes](phase372_native_alpha_omission_readback.json)

To reopen the retained private reports and matrices:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
python "$d/phase291_320/audit_phase372_native_alpha_omission.py" \
  --report "$p/phase372-native-alpha-omission-20261209-174314.json" \
  --phase368-report "$p/phase368-real-scene-mean-vjp-20261209-173152.json" \
  --out "$p/phase372-independent-$(date +%Y%m%d-%H%M%S).json"
```

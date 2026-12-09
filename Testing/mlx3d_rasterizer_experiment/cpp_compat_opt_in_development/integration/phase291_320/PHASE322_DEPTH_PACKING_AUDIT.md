# Phase 322 tile-depth packing audit

The selected bounded tile planner assigns one contiguous run of source slots per Gaussian with a prefix sum. Within that run, slots enumerate the overlapped tiles. It sorts each slot using an unsigned 64-bit key with tile ID in the upper 32 bits and quantized camera depth in the lower 32 bits. The pinned MLX 0.32.4 `argsort` API contract is stable, preserving input order for equal keys. Since the input slots are Gaussian-major, equal depth keys within one tile retain ascending Gaussian-row order. Both saved M4 captures exactly match that CPU ordering.

## Overflow condition

In float32 the scalar `0xffffffff` rounds to `2^32`. The multiplication by `2^32` exactly scales a float32 fraction. A quotient of 1 therefore produces a quantized value with bit 32 set after conversion to uint64. The bitwise OR inserts that bit into the tile field. The denominator includes a `1e-6` pad in float32. For finite nonnegative span below 32, it increases the denominator by at least one representable step. At span 32 and above, it rounds away. A row whose float32 numerator equals that denominator then reaches 1. The maximum-depth visible Gaussian commonly supplies that row. Insufficient precision can round additional numerators to the same value.

All rows enter the minimum and maximum before normalization. Only rows with camera depth above 0.01 expand into tiles. An invisible row can increase the span and cause several visible rows to overflow the depth field. The saved CPU fixture demonstrates this with a far-behind row that never enters the interaction list.

An even tile gains one in its packed tile field on overflow, mixing its key with keys for the following odd tile. An odd tile retains its field but the packed key loses the intended far-depth low field and acts as depth zero. The prefix offsets still come from the original unsorted tile IDs, so the even-tile mismatch can present the compositor with Gaussian rows from another tile. The legacy forward and projected backward both traverse the same affected list and the Phase 321 path inherits it. A derivative test with the erroneous list frozen can therefore pass while rendering the wrong tile membership. The original depth-order tie and the packed-key overflow are distinct. In an independent CPU compositor, the even-tile witness rendered black with the original list and reached 0.55067 RGB with saturation. The maximum absolute color derivative under the fixed signed cotangent was 0 with the original list and 0.10463 after saturation.

## Retained M4 captures

The CPU audit reconstructs FP32 depth from the stored checkpoint and camera, radii from the saved projected covariances, and each interaction list from the captured projected centers. Neither original failure shows modeled overflow or spill. The reconstructed offsets and full Gaussian ID order agree exactly with both saved M4 lists. These two traces identify no link between this defect and their recovery failures.

| Original failure | Interactions | Depth span | Invisible Gaussians | Equal-key adjacencies | Modeled spills |
|---|---:|---:|---:|---:|---:|
| Phase 296 | 81,391 | 4.961264 | 116 | 570 | 0 |
| Phase 287 | 118,947 | 8.555594 | 453 | 872 | 0 |

[CPU witness and receipt digests](phase322_depth_spill_audit.json)

## Derived repair and qualification

Within the existing packed-key format, saturation immediately after uint64 conversion can confine depth to the field. Use a true uint64 mask value for the saturation limit. A low-bit mask would set overflowed depth to zero and preserve the odd-tile ordering error. The repaired path must preserve all keys for the unaffected case, including tie order, and retain the current two-million interaction cap.

Use a derived path in Phase 322 and keep the separate Phase 321 comparison against frozen forward intact. Physical checks should verify that packed tile IDs reconstruct the paths used to compute offsets, then compare sorted tile-list contents and RGB to an independent correctly segmented reference for both witness layouts. Exercise invisible extrema, exact and quantized ties, widths divisible and indivisible by tile width, and near-cap list sizes. Validate signed-upstream VJP on affected tiles and bitwise parity with the original path on unaffected scenes before deciding integration. Physical evidence is pending.

## Reproduction

Use the pinned NumPy environment and active checkout. The original archive locations and identities are recorded in the [Phase 297 replay](PHASE297_ORIGINAL_CHECKPOINT_REPLAY.md).

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
PYTHONPATH="$PWD" python "$d/phase291_320/audit_phase322_depth_spill.py"
```

Supply one `--original CASE CAPTURE CHECKPOINT IDENTITY` per saved archive to reproduce the matched-list counts.

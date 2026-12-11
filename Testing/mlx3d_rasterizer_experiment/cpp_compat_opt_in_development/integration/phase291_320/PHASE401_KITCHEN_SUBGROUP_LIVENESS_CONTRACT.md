# Phase 401 Kitchen backward subgroup liveness

Phase 398 left raster backward as the leading measured stage on the ordinary Kitchen state and close to loss on the active Kitchen state. Room still favored loss. This is a Kitchen experiment on both authentic Phase 398 compact-loss states. Before GPU dispatch, authenticate the frozen Phase 399 report and its guarded worker. Its exact active and ordinary state proofs must agree that tile partials lead. In each case require Phase 399's routing gate, a tile-partial median at least 1.0 ms above the next measured backward substage, and a tile-partial median at least 10% of the separately measured complete step. Those fenced timings overlap their enclosing stage.

## Fixed-order change

Use the frozen kernel in `mlx_gs/training/deterministic_shape.py` and change only its tile-local partial reduction. Keep the same lane predicate (`in_image`, `j < end`, `alpha >= 1/255`), use the same alpha helper, and retain the same forward and reverse replay, factor arithmetic, suffix recurrence, clamped fallback, directional pullback, and full interaction plan. Each of the eight SIMD groups computes a uniform `simd_any` on that lane predicate. A live group runs the original 17 `simd_sum` operations. A dead group has its lane 0 write positive zero to all 17 subtotal slots, overwriting any previous row's values. Keep both unconditional threadgroup barriers, the same ascending addition of eight subtotals, and the original final Gaussian-major serial reduction over the full stable order. The original two-million cap still charges every interaction. Keep the Phase 387 compact loss in both comparison arms.

SplatX Metal's pinned implementation provides a source reference for the SIMD-uniform liveness mechanism. It also replays from a different transmittance representation and scatters floating atomics across groups. Those paths have different arithmetic and reduction contracts. This experiment implements the liveness idea using Splat-Apple's original arithmetic and ownership. [SplatX Metal subgroup predicate at the frozen pin](https://github.com/PoSTMEDIA-AI/splatx-metal/blob/9ae5f66040bc9f255549cdf1ee95c8d2987bfc05/Sources/SplatXKernelSrc/Rasterize3DGSBwd.metal#L185-L211)

Phase 372's native certification covered 382,290 Kitchen row–tile interactions with every pixel below cutoff, and Phase 379 verified exact native backward on separately compacted lists. These are prior captured states. Phase 189 exact hierarchical culling and Phase 373 exact compaction missed their end-to-end cost gates. Phase 401 keeps all rows and omits only the SIMD sums for dead groups. [Native alpha certificate](PHASE372_NATIVE_ALPHA_OMISSION_RESULTS.md) · [Native compact-list VJP](PHASE379_COMPACT_DIRECTIONAL_VJP_RESULTS.md) · [Compaction cost](PHASE373_COMPACTION_COST_RESULTS.md) · [Hierarchical culling cost](../PHASE189_EXACT_HIERARCHICAL_CULLING_QUALIFICATION.md)

## Admission and measurements

In separate untimed diagnostics on the two frozen Kitchen states, run the existing alpha and early termination replay and save each fixed row × SIMD group liveness flag matrix with its SHA. Retain the actual input IDs, offsets and reducer's packed-key permutation for both arms with the private partials. Verify the permutation independently by a stable sort of the original row IDs. Proceed to timing only if at least 20% of all row × eight groups are dead in each state. Keep these diagnostics, source compilation, candidate construction, and raw field readback outside timing. Do not clear a compiled kernel cache during the timed path.

Check exact native bytes in the full 17-field partial buffer. Verify loss, RGB, all five gradients, optimizer, and all 19 checkpoint tensors plus the full checkpoint bytes after the same actual v4 update. Also exercise signed cotangents, a group with mixed active and inactive lanes, a tile with wholly dead groups, an out-of-image edge, and the same cutoff and early-termination ownership. Include a cancellation case against the established Phase 321 serial-reduction oracle. The CPU preflight only verifies source anchors, guard ownership, and all-dead identity. It does not validate Metal arithmetic.

If both states pass the exactness and opportunity gates, record two warm and twelve measured alternating complete synchronized training-step pairs per state. Enter and exit the candidate substitution outside the stopwatch. Materialize the actual update and its optimizer/bookkeeping state. Capture raw durations, active and cache allocator readings, and p90. Require a median paired candidate/control ratio at most 0.98 on each state before requesting wider training or recovery. If either state fails exactness or its cost gate, preserve the failure and keep the route experimental. Do not infer Room, reconstruction, renderer, or production qualification.

Use the existing machine-wide serial lease, two readings no higher than 15% separated by at least two seconds before admission, 20% free memory, four-second settling, 6 GiB MLX cache, and 13 GiB observed live plus cache. Leave the original cap and qualified paths untouched. Keep raw witnesses private.

## CPU-only source preflight

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
python "$d/phase401_raster_subgroup_liveness.py" --out "$CPU_PREFLIGHT"
```

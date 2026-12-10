# Phase 351 exact preview interaction ceiling

Qualify the public corrected renderer on the M4 with two separately admitted, fresh CLI processes. Both use the same pinned preview and tile planners. One process accepts exactly 2,000,000 tile interactions. The other rejects 2,000,020 before tile expansion or compositing. The existing two-million limit, 20% minimum free memory, 15% shared-GPU ceiling and preview allocator bound apply.

Both synthetic checkpoints contain 6,061 visible Gaussians at unit depth with an identity camera and 352 × 240 raster. The 6,060 high-opacity rows each span all 22 × 15 tiles. The final transparent row has a 151-pixel radius and shifts from a 20 × 10 to a 20 × 11 clipped footprint. This changes the exact count by 20 without triggering the depth-key overflow path. The CPU readback authenticates the v2 checkpoint through the active renderer loader, independently projects each ellipse and counts its tile rectangle. The broad rows give a conservative 11 iterations per pixel through the compositor's existing early exit. An independent alpha bound establishes constant expected decoded RGB (55, 127, 199). No dataset images are opened.

For the accepted checkout command, require the corrected renderer, exact descriptor and checkpoint digests, population and size, matched JSON receipt and stdout, exact 2,000,000 interactions and recomputed PNG checksum. Decode and check every RGB pixel. For the refusal, require exit 1, the exact cap error on stderr, empty stdout and no output directory. The public error arises in the corrected planner's count check, before constructing tile IDs. Each child inherits the otherwise unchanged lock and runs serially. Preserve readback hashes from both success and refusal.

Use the pinned interpreter and fresh output paths.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
python "$d/run_phase351_preview_capacity_boundary.py" --cpu-preflight "$p/phase351-synthetic-new" --out "$p/phase351-cpu-new.json"
python "$d/run_phase351_preview_capacity_boundary.py" --attest-m4 --out "$p/phase351-capacity-new.json"
```

[CPU readback](phase351_preview_capacity_cpu_readback.json)

# Directional training replay visit boundary

The v4 streamed trainer charges directional replay for the full local membership list at each selected interaction. One synthetic training camera produces a 16 × 16 image and one tile. It places 1,415 visible, identical rows at depth 1/64 with identity pose, centered at pixel (8, 8). The projected covariance is diagonal with a native-style normalized determinant near 5.53 × 10⁻⁶, inside the eligibility ceiling of 2⁻¹⁵. The determinant is about 23,757, above the clamp. Every row occupies one tile, so the original list contains 1,415 entries and the directional worklist would charge 2,002,225 visits.

The generated RGB8 frame contains 768 bytes. Pixel (x, y) has channels (16x, 16y, 128 + 4x). The synthetic protocol, descriptor, geometry, target index and frame all have recorded digests. The CPU preflight uses the production authenticator and the literal validation CLI. The CPU control checks that a 1,414-member one-tile worklist admits 1,999,396 visits and keeps stable row order. It also checks the full error text for the 1,415-member refusal.

## Guarded native acceptance

Run one fresh isolated worker with the shared 15% dual-read GPU gate and the frozen dependency inventory. It reconstructs and authenticates the exact CPU fixture. One literal v4 training subprocess attempts its first update from the synthetic data. Require exit 1, empty stdout and this exact stderr:

```text
Streamed prepared training failed: Directional mean replay needs 2,002,225 tile visits, above the 2,000,000 budget
```

The CLI output path must be absent and the fixture digests must match after refusal. The frozen source checks the worklist before creating or calling the directional factor and replay kernels. This checks the replay-work limit through the actual training entry point. Phase 351 covers the independent preview interaction-list limit. The positive worklist control runs on CPU.

[CPU fixture and boundary proof](phase378_directional_visit_cpu_readback.json)

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
s=$(date +%Y%m%d-%H%M%S)
python "$d/run_phase378_directional_visit_boundary.py" \
  --cpu-preflight "$p/phase378-fixture-$s" --out "$p/phase378-cpu-$s.json"
python "$d/run_phase378_directional_visit_boundary.py" \
  --attest-m4 --out "$p/phase378-directional-visit-boundary-$s.json"
```

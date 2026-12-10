# Integrated directional gradient check on retained Kitchen and Room inputs

Phase 368's isolated directional kernel corrected the frozen witnesses. This probe exercises the integrated v4 renderer and its custom VJP on every eligible row in those same camera states. It authenticates the original training-only checkpoint geometry and the exact native Phase 368 archives. It reads only the retained loss and signed cotangent arrays, along with projected geometry and ordered interactions. No pixels are read from prepared target shards or source images.

- Kitchen retains camera 49, array row 713, one selected tile.
- Room retains camera 138, array rows 298 and 2209, each with 16 tiles.

Use the same checkpoint's parameter bytes separately as fixed inputs to the v3 and v4 functions. No session resumes from another backend's identity. Compute both gradients without an optimizer update and keep the selected backend unchanged. Require actual native projection and saturated ordered list byte parity with the retained archive. Each v4 VJP must invoke the production directional pullback once and select the archived geometry's same rows. Verify the actual directional launch arguments against the archived projection arrays, cotangent and ordered interactions after evaluating the VJP. Require exact v3/v4 forward RGB, the four unchanged non-mean tensors, every unselected mean bit, and exact equality of each selected mean to its integrated direct output. Require the original v3 mean gradient to match the retained baseline exactly.

For every selected row, sum the independent FP64 ordered raster derivative across its actual native tiles. Use the retained native projected arrays and exact captured image cotangent, then push the projected gradients through the smooth independent FP64 world projection. Require centered differences at 1e−6 and 5e−7 to agree under 2e−7 absolute plus 2e−4 relative. Measure the v4 result under the unchanged 8e−6 absolute plus 3e−4 relative tolerance. Record the independent pure FP64 projection comparison and its branch differences as diagnostics, outside the fixed-native-forward gate.

If the native mask differs from the fixed rows, preserve its full mask and score only the overlapping frozen rows. The exact-mask gate fails, so unexpected work cannot expand the independent CPU comparison. The harness writes the actual gradients, RGB, masks and native projection arrays to local private archives. A validly executed numerical miss remains in the archived matrix and fails the scientific verdict. No runtime code ships from this phase. There are two serialized M4 workers, under the existing 15% admission, 20% free-memory, 6 GiB cache, 13 GiB live-plus-cache and 2,000,000-interaction limits. No training, checkpoint publication, or quality scoring occurs.

From the selected checkout and pinned interpreter:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE368_INPUT_ROOT="$p"
export PHASE375_CAPTURE_ROOT="$p/phase368-real-scene-mean-vjp-20261209-173152_artifacts"
python "$d/run_phase375_integrated_directional_vjp.py" --cpu-preflight --out "$p/phase375-cpu-new.json"
python "$d/run_phase375_integrated_directional_vjp.py" --attest-m4 --out "$p/phase375-native-new.json"
```

[CPU preflight](phase375_cpu_preflight.json)

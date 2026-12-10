# Real-scene fixed-input checks for two mean pullback formulations

Use the two witnesses preselected in the authenticated Phase 364 CPU census before running a numerical comparison. The selection sorts by greatest accepted pixel-row visits, smallest trace-normalized determinant, then lower view and array-row index. Keep the exact selection if a native case falls outside the gate. Do not substitute another row after scoring.

| Scene | Authenticated endpoint | Frozen training view | Array row / stable ID | CPU accepted visits | CPU clipped tiles |
| --- | --- | --- | --- | ---: | ---: |
| Kitchen, 640 × 480 | Corrected step 600, Phase 353 | 49, train-0049 | 713 / 880 | 256 | 1 |
| Room, 384 × 256 | Corrected step 121, Phase 358 | 138, train-0138 | 298 / 310 | 4,096 | 16 |

Each endpoint contains 4,096 Gaussians. Their original shape, RGB, covariance and corrected saturated-key planner remain in the baseline. The probe opens the authenticated prepared store and reads one RGB8 train frame per scene, binding its selected target-index entry and payload digest to the recorded frame. No source photo, development frame or final frame is decoded. Apply the existing training loss to the corrected forward to obtain the first image cotangent. For the second cotangent, use seed 368 and a signed uniform distribution in ±0.125 on every actual native tile containing the witness, in increasing tile order. Calculate both VJPs from the fixed checkpoint. There is no optimizer update, training continuation, published model or native rendering change.

Recompute the exact corrected forward independently from the retained projected arrays and list, then require its bytes equal the existing corrected renderer result. Obtain the existing fixed-order projected center and conic cotangents by calling the baseline backward on that same list. Feed them to the already-tested Phase 363 kernel by authenticated-row order. Recheck the selection mask against the Phase 362 float32 gate. Require all unselected world-mean bytes, including signed zeros, to be equal to the original baseline. Record actual witness interactions, membership tile IDs, preceding memberships and accepted witness visits from FP64 raster replay on actual native projected arrays. Phase 364's predictions and actual native planning are distinct. The illustrative largest allowed witness support for the independent CPU oracle is 64 tiles.

Run the Phase 367 directional factor and tile probe on those same retained native inputs and each image cotangent. Reuse the captured native conic for alpha and the mean-center term, and use the stabilized factor only for the directional covariance contraction. Within each tile keep the actual ordered interaction list, alpha cutoff and early termination. Accumulate the tile partials into one float32 world-mean vector in increasing native tile order. Archive the per-tile vectors and lane flags, check that each active lane meets the alpha cutoff, and compare the actual flags against the FP64 fixed-native-input reference. Only the preselected witness is replaced in this sample, leaving every nonwitness byte unchanged.

Use an independently coded FP64 ordered tile-local compositor with the actual sorted membership and native projected inputs. Sum the witness's analytical image-center and conic derivatives across all its tiles. Compare the Metal mean output against both the independent world chain on the exact captured native projected cotangent, and the full product through the FP64 raster derivative with the same captured native projection. Use centered world differences at 1e−6 and 5e−7, convergence at 2e−7 absolute plus 2e−4 relative, and evaluation at the unchanged 8e−6 absolute plus 3e−4 relative. The FP64 world-projected comparison keeps the native planner ordering but uses separate true FP64 projection inputs. Report its output and branch changes separately.

Keep separate verdicts. The reduced diagnostic requires stage-local and fixed-native-forward product agreement on both cotangents and both witnesses. The directional diagnostic requires fixed-native-forward product agreement and exact active-lane flags, alpha cutoffs, mask and nonwitness bypass on both scenes. Preserve any failed reference convergence alongside the native arrays and mark the corresponding gate incomplete. A numerical miss retains all private outputs and fails the corresponding gate. The supervisor can complete its execution successfully even when the matrix records a numerical miss. No result promotes a runtime trainer. The frozen CPU oracle reproduced the Phase 355 single-tile derivatives bit for bit and passed an independent finite-difference check over four tiles, including partial edge tiles.

Run two serialized M4 workers under the existing 15% admission ceiling, 20% free-memory floor, 6 GiB cache and 13 GiB live-plus-cache guards, and 2 million interaction limit. Archive native arrays and directional lanes privately. The reduced candidate emits one row per Gaussian and the directional probe emits one 256-lane tile at a time. Publish hashes, metrics and explicit verdicts. Record per-probe time as a diagnostic, with no throughput comparison.

From the selected checkout and pinned interpreter with original private artifacts:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE368_INPUT_ROOT="$p"
python "$d/run_phase368_real_scene_mean_vjp.py" --cpu-preflight --out "$p/phase368-cpu-new.json"
python "$d/run_phase368_real_scene_mean_vjp.py" --attest-m4 --out "$p/phase368-native-new.json"
```

[CPU authentication readback](phase368_cpu_preflight.json) · [Score-free selection](phase364_conditioning_readback.json)

# Phase 364 conditioned-row census at retained endpoints

The CPU census authenticated the corrected Kitchen checkpoint at step 600 and the corrected Room checkpoint at step 121. It used authenticated pose and intrinsic arrays in the exact prepared train-role order. Each checkpoint contains 4,096 rows. The two camera sets expose 2,072,576 camera-row pairs. The inputs were checkpoint and camera metadata only.

| Count | Kitchen, 255 views at 640 × 480 | Room, 251 views at 384 × 256 |
| --- | ---: | ---: |
| Near-band pairs, 0.01 < z ≤ 0.02 | 251 | 13,440 |
| Eligible pairs under the exact Phase 362 gate | 32 | 160 |
| Cameras with any eligibility | 25 | 60 |
| Highest eligible count in one camera | 3 | 9 |
| Distinct eligible Gaussian stable IDs | 26 | 147 |
| Highest eligible checkpoint array index | 4,067 | 4,085 |
| Eligible pairs with nominal integer-raster overlap | 0 | 0 |
| Eligible pairs with a pixel at or above the shader alpha cutoff | 30 | 160 |
| Eligible pairs with a layer accepted after depth ordering and transmittance | 30 | 113 |
| Cameras with any accepted eligible layer | 24 | 51 |
| Total accepted eligible pixel-row visits | 7,680 | 41,731 |

The selection emulates float32 projection in the baseline matrix-operation order and includes the 0.3 covariance ridge, positive trace, determinant above 1e−6, and 0 < ρ ≤ 2⁻¹⁵, where ρ is the trace-normalized determinant. The factorized float64 projection and the ±1 float32-ULP gate bracket agree on every selected pair. An independent smooth float64 reference checked edge rows and every near-band row at every camera. The largest scaled conic discrepancy was 5.57e−17. The readback also lists counts for ρ ≤ 2e−5 and an extended depth band for comparison.

The current planner clamps each footprint edge into the available tile range. An outside radius square can therefore allocate boundary tiles. The nearest eligible radius square had a gap above 31,981 pixels from the integer raster. The half-pixel extent also found zero overlap. Every eligible pair nevertheless had a clipped tile lane. The CPU replay used the existing integer pixel centers, saturated depth bins, stable row order for equal bins, alpha ≥1/255, and early termination before transmittance drops below 1e−4. Alpha qualification precedes occlusion in the table. Accepted visits count individual Gaussian layers and can share the same pixel with other layers. The Room case with the greatest per-pair support accepted 4,096 pixels across 16 clipped tiles.

Both endpoint scenes exhibit the conditioned regime. The selected fractions are 0.0031% and 0.0156% of all camera-row pairs. Native follow-up can use these counts to separate the fixed selection cost from the selected-lane cost. Preserve current raster support when testing the mean-pullback candidate. Viewport changes require a separate rendering contract because dropping these clipped lanes changes eligible layer contributions.

For each scene, the follow-up witness is the accepted pair with the largest accepted pixel count. Break ties by lowest float32 ρ, then lower camera index and checkpoint row. The selected camera and source file are both training roles.

| Scene | Camera index / checkpoint row / stable ID | Accepted pixels | Clipped tiles | Preceding memberships across those tiles | Total view interactions |
| --- | --- | ---: | ---: | ---: | ---: |
| Kitchen | 49 / 713 / 880 | 256 | 1 | 0 | 668,797 |
| Room | 138 / 298 / 310 | 4,096 | 16 | 1,090 | 64,085 |

The readback records the authenticated target-index digests and shard slots for both witnesses. It also binds their staged source file names and hashes to the original training-only provenance. Selection used the recorded photometric alpha and transmittance rules on projected model geometry before any target pixels were read.

[Source-safe readback](phase364_conditioning_readback.json)

## Reproduce

Provide the exact retained checkpoints, their corrected v3 descriptors, and their prepared geometry stores. The script authenticates the referenced historical evidence and writes a fresh source-safe JSON report.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
python "$d/audit_phase364_conditioning.py" \
  --kitchen-descriptor "$P345_KITCHEN_V3" --kitchen-storage "$P341_STORAGE" \
  --kitchen-checkpoint "$P353_STEP600" --kitchen-protocol "$P331_KITCHEN_PROTOCOL" \
  --room-descriptor "$P358_ROOM_V3" --room-storage "$P358_ROOM_STORAGE" \
  --room-checkpoint "$P358_STEP121" --room-protocol "$P358_ROOM_PROTOCOL" \
  --out "$NEW_CENSUS_JSON"
```

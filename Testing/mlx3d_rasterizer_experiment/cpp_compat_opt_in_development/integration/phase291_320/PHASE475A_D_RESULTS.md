# Room 475A–D · Map diagnosis and training graph

## Evidence and decision

The [repair contract](PHASE475A_G_CONTRACT.md) retains the original 255 training names, independently authenticated map controls and the initial alignment criteria. No development or final pixels were accessed. The CPU database screen matched the original 1,272,470 feature rows and the historical SQLite header-only proof. All original training artifacts remain immutable.

The primary map had just 1, 0, 0 and 2 unique landmark correspondences for DSCF4973.JPG through DSCF4976.JPG. The secondary model had 684, 620, 338 and 271 tracked observations. In the main map even the two preceding views DSCF4971 and DSCF4972 had only 11 and 7 observations. The primary median camera step after the 4950 boundary was only 0.0002163 times its earlier median. The focal length differences were under 0.3%.

The 20 shared cameras provided 5,963 shared feature observations and 1,289 landmark pairs. A robust 3D fit and an independent camera fit each passed zero of the 20 full bidirectional checks. Any two cameras meeting the five-degree rotation limit must have relative orientation votes no more than ten degrees apart. Exhaustive compatible-subset enumeration found at most 14 cameras overall or 12 with the required observation counts. This rules out transferring poses under the 15-camera gate. No alignment thresholds were relaxed.

The replacement graph adds missing pairs within the final 32 training images, between the final six and the first 223 and at separations 3, 5, 6 and 7 throughout the sequence. The 28,021 exclusions in the temporary matching database were absent from the candidate. Two independent checks confirmed exact original feature content and 1,785 original pair rows per table. Of 2,579 additions, 1,057 provided verified geometry and 313,431 inlier matches. The four missing views gained 43, 36, 34 and 40 new neighbors among the original 251. These are pair matches only. Phase 475E tests actual 3D support without imported poses.

## Private SHA-256 references

| Check | Digest |
| --- | --- |
| Database screen | 5bf3f5b7ae2c93c6ec78177a8e94f44f4be8324e1b7bc324f19fb593936f5815 |
| Shared observations | 0103b73774f5975044ab2b7c6f709824154b9f11482f5bbecdb2c23069b31ad9 |
| Landmark fit | 09914bca51d892bf42114e23fe7b17f80d105146794d21764c1ae7bc9b7d2b0a |
| Camera fit | 56d961d9481a6be0485098afc23e5ba492033009da3ac27b886c8f6d593b23f9 |
| Orientation bound | 30f30b67b38139dd0af1ad7f021a000da4787d4abf0d6431775a5d7cfdf6644a |
| Matching receipt | dd82abbedb7a89986b24783aef03dc684e6760e8d2fe5ccddb414f8de7b4be7a |
| Training candidate | 561c3f8f80d6915a15b4246432e19bd0bbfb49eb63a6ca9f157458e1a4ca945e |

## Reproduction

Use the original Phase 326 training-only run under the private results directory R, the original wheel W and its verified extracted packages in PKG. Use Python 3.11.16 from triangle_splatting, NumPy 2.4.6, SQLite 3.53.4 and CPU PyCOLMAP 3.13.0. Execute serially, with a 1,800-second deadline per numerical job. OUT must be an unused private path. The matching output is a fresh direct child of R.

```sh
umask 077
D=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
export PYTHONPATH="$PKG:$D" PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
for mode in inventory landmarks cameras
do
  "$PY" -BsP "$D/phase475_alignment.py" --root "$R" --wheel "$W" --mode "$mode" --out "$OUT-$mode.json"
done
"$PY" -BsP "$D/phase475_orientation_bound.py" --root "$R" --wheel "$W" --out "$OUT-bound.json"
"$PY" -BsP "$D/phase475_pairs.py" --root "$R" --wheel "$W" --out "$R/$NEW_PAIRS"
```

## Decisions

- 475A · PASS. Authenticated both partial maps and measured the loss of support.
- 475B · REJECTED. Landmark fit failed the transfer criteria.
- 475C · REJECTED. Camera fit failed. No global similarity can meet the frozen criteria.
- 475D · PASS. Expanded the training graph from 1,785 to 4,364 pairs without modifying the original.

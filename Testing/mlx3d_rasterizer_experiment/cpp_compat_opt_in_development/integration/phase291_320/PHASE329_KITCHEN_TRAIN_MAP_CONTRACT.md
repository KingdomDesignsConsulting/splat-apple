# Phase 329 train-only Kitchen reconstruction

Use the exact Phase 328 cohort manifest pinned by SHA-256 `9852514bfa8cad69bd78e760749eda4ad20c894e4d650803c0d8afa38f94fdaa`. Stage and hash only its 255 training files in a new private directory. The initial camera model is a single PINHOLE. Its intrinsics and poses come from the staged training images and their calibrated reconstruction. The development and final images, supplied all-view calibration, and supplied poses, map and features are outside the mapper inputs. The shared Room audit functions remain byte-identical.

Use the pinned PyCOLMAP 3.13.0 CPU wheel, seed 17, three CPU threads for feature extraction, matching and mapping, and one thread for BLAS. Set SIFT `max_num_features` to 4096 and maximum image size to 1600. First generate the validated quadratic graph of 1,785 pairs at filename-order training gaps 1, 2, 4, 8, 16, 32, 64 and 128. Preserve that database. Then use sequential overlap 8 with quadratic mode disabled on a separate copy. The union adds exactly 999 edges at gaps 3, 5, 6 and 7 and preserves every original pair row and feature payload. Require the expected 2,784 exact pair IDs in both full match tables. A nominal overlap increase in quadratic mode alone produced an identical graph in Room.

Run CPU incremental mapping from scratch with at most 35 global bundle-adjustment iterations and a 1,800-second mapping deadline. Supply a disposable database copy. A byte change to that copy must reproduce the immutable matching database by reversing only the two SQLite header counters. The original feature and matching database snapshots stay immutable. Select the model by registered camera count, point count and model ID. Apply the existing requirement of 255 registered training images, one finite PINHOLE calibration, valid feature-index backlinks, at least 4,096 points and no tracks supported by only one camera. Keep partial outputs and the original reasons if the gate fails. Record fitted intrinsics, source hashes, model registration, track and reprojection diagnostics.

The ready private output uses `receipt.json`, `sparse/0`, `train_images` and immutable `training.db`. The development poses require a separate authorized localization stage against this frozen map. The final cohort remains sealed.

From the active checkout with the isolated pinned PyCOLMAP extraction on `PYTHONPATH`:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
py=/opt/homebrew/Caskroom/miniconda/base/envs/triangle_splatting/bin/python3.11
out="results/phase291-320/phase329-kitchen-$(date -u +%Y%m%d-%H%M%S)"
"$py" -u "$d/run_phase329_kitchen_train_map.py" --images "$KITCHEN_IMAGES_2" \
  --manifest "$d/phase328_kitchen_metadata_split.json" --wheel "$PYCOLMAP_WHEEL" --output "$out"
```

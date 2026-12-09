# Phase 326 fresh CPU Room training map

Use the Phase 325 manifest pinned by SHA-256 `adce91b1fb6ee72c700b60c729d5942db96ab9ceb0348292dbe07593f28f8952`. Copy and hash only its 255 training images from the supplied Room `images_2` variant. The 15 development and 41 final images are absent from this process. Initialize a new feature database and estimate the shared PINHOLE calibration and world-to-camera transforms during mapping. The supplied all-view database, model, poses, landmarks and camera calibration are outside the runner inputs.

Reuse the pinned PyCOLMAP 3.13.0 arm64 CPython 3.11 wheel with SHA-256 `6f1c0e6c7594caaa5fd3f556a01a349ddeb41f1c5b06579eeb51acb14395f606`. The launcher checks the wheel and installed package bytes. Set three CPU threads for SIFT, matching and bundle adjustment, and one thread for BLAS. Extract up to 4,096 features per view at a maximum dimension of 1,600 pixels. Use sequential matching with overlap 12 and quadratic pairs, a CPU incremental mapper, seed 17, 35 global bundle-adjustment iterations and a 1,800-second mapping deadline. Select the plural-model output by registered camera count, point count, then model ID. The CPU method requires no graphical application. Missing or incompatible PyCOLMAP is a toolchain blocker.

Require exact training image registration, one valid PINHOLE camera, at least 4,096 mapped points, at least two distinct observations per track, and valid keypoint backlinks. Check that all database features and matched pairs use training IDs only. Preserve the staged copy, database, logs, receipts and partial map in a fresh private output directory. Publication uses the split and model hashes, calibration, registration counts and independent audit. The development and final localizers use the frozen training map and a separate feature store.

From the active checkout, set `ROOM_IMAGES_2` to the authorized shared Room `images_2` directory. Set `PYCOLMAP_WHEEL` to the retained wheel, and set `PYTHONPATH` to its isolated extracted package location.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
py=/opt/homebrew/Caskroom/miniconda/base/envs/triangle_splatting/bin/python3.11
out="results/phase291-320/phase326-room-$(date +%Y%m%d-%H%M%S)"
"$py" -u "$d/run_phase326_room_train_map.py" --images "$ROOM_IMAGES_2" \
  --manifest "$d/phase325_room_metadata_split.json" --wheel "$PYCOLMAP_WHEEL" --output "$out"
```

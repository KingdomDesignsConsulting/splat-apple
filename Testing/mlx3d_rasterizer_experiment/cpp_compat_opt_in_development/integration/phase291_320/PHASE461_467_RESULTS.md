# Phases 461–467 · Registered Room reconstruction inputs

## Boundary and reproducibility

See the [contract](PHASE461_475_CONTRACT.md). Original map validation remains incomplete. The integration accepts 251 of 255 staged training roles. No pixels from the other four, 15 development or 41 final views were consumed. All five original map files matched. Pose estimation uses existing training feature tracks and landmarks, without the archived pose as a seed. The qualified bundle-adjusted calibration stays fixed for training.

The first DLT implementation failed on convergence, outlier sensitivity and a 12-track implementation cutoff. The revised implementation uses deterministic subset proposals, scaled refinement and the six-point DLT minimum. The original 1 degree, 3 pixel median and 90% positive-depth gates did not change. Two cameras have sparse support at 7 and 11 observations. Independent CPU replay measured 310,412 observations, maximum rotation delta 0.148515 degrees rounded up, maximum per-camera median 1.90314 pixels rounded up and 100% positive depths. Scrambled, short, collapsed and nonfinite fixtures failed. Regression SHA-256 49e833fabff6407f0861a64510ea915931671518390e80c826e2ea1f219d54d5.

The fresh registered pack matched Phase 358 despite intervening source changes. The verified Phase 358 step-121 model supplied the five warm-start parameter arrays. Fresh optimizer state and lineage start at step zero. Phase 380 seed 38001 and the order starting with train-0138 are preserved. Preparation SHA-256 6bf915cd9d996e212b4b594ae9184641ee909ae2d8caf251741bb068889f48f2.

Run from the experiment checkout in the pinned splat_apple environment. Use an absolute private results root with historical evidence and new output names. Repeat the first command with another unused directory for the deterministic comparison.

```sh
umask 077
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
D=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
ROOT="$PWD/results/phase291-320"
python -B "$D/prepare_phase461_room.py" --root "$ROOT" --out "$ROOT/$NEW_PACK"
export PHASE468_PREP_SHA256=6bf915cd9d996e212b4b594ae9184641ee909ae2d8caf251741bb068889f48f2
export PHASE380_ROOM_FIXTURE="$ROOT/$NEW_PACK/directional"
python -B "$D/run_phase468_room_reconstruction.py" --cpu-preflight --out "$ROOT/$NEW_CPU"
```

Independent replay matched 46 files (148,672,533 bytes). Audit c1dd08035d9e3da51b1bafe9e00b92beb54934b552b27a1768a9158cf5ce5b7b. The original quality decision remains incomplete. Preflight f4f29498149886bab7ae797b8c9dd0a718b7b7f4ac3d8d8ae1f57731c92fda9f binds the 100 sources and four guarded jobs. Earlier harness test fixtures lacked wrapper metadata or compared function identity through a wrapper. They remain private alongside the corrected negative and manifest mocks b29c8717f4107c66c37d9fbcbd7c33b17abe4f3adc8d775db0b6005ead20943f and 2a1395c16c8e59e172b0900a558e291b69985bdf7b6013d6b1f7bc48527cced5.

## Decisions

- 461 · PASS. Froze the training-only integration contract.
- 462 · PASS. Verified 251 registered roles and 44,676 points.
- 463 · PASS. Re-estimated all registered poses. Two have fewer than 12 observations.
- 464 · PASS. Rebuilt 16 shards containing 74,022,912 target bytes.
- 465 · PASS. Two packs matched. Seven mutations and output reuse rejected.
- 466 · PASS. Verified warm-start parameters and unchanged calibration with no optimizer carryover.
- 467 · PASS. Bound a fresh four-job CPU preflight to the rebuilt store.

# Phase 299, 317 and 318 physical run commands

The three completed runs used one Mac mini M4 host and three sequential supervisors. The selected Phase 260 trainer and Phase 295 filename-order models were frozen before final scoring. The public worker manifests pin actual sources, admission checks and artifact hashes. Raw data, checkpoints and output directories remain private.

From the original project root, the operator supplied the following environment and ran the programs using the Python interpreter from the splat_apple Conda environment. The original Phase 299 attempt at source 49705d4 stopped during graph construction with zero completed workers; its output name was phase299-shape-20261209-013854.json. Source b7f032c corrects the camera scalars used in the comparison. The two subsequent evaluation and recovery programs are byte-identical to their original freeze.

The commands below identify the previously executed runs. The output files and the three final scoring reservations already exist. Reproduce the public metrics from the retained receipts. Executing the final evaluator on a scored seed would hit its exclusive reservation.

```zsh
export BONSAI_IMAGES_2="$PWD/Scenes/360_v2/bonsai/images_2"
cd Phases/active
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
r=results/phase291-320
stamp=20261209-014107
python "$d/run_phase299_shape_probe.py" --attest-m4 --out "$r/phase299-shape-$stamp.json"
python "$d/run_phase317_318_frozen.py" --stage 317 --attest-m4 --out "$r/phase317-final-$stamp.json"
python "$d/run_phase317_318_frozen.py" --stage 318 --attest-m4 --out "$r/phase318-continuation-$stamp.json"
```

The retained original checkpoint replay has its own [Phase 297 commands](PHASE297_ORIGINAL_CHECKPOINT_REPLAY.md).

# Reproduce the reconstruction foundation

In an idle active checkout with no uncommitted changes, fetch and select the experimental branch. Execute only on the documented M4 with working process enumeration, shared lease and pinned Conda environment. Paths below use the documented shared project layout. Set equivalent absolute asset paths if the local layout differs.

```zsh
# Begin at the original project root containing Phases/active.
export BONSAI_IMAGES_2="$PWD/Scenes/360_v2/bonsai/images_2"
export TRAIN_ONLY_SPARSE="$(cd ../triangle-splatting/pruning_diagnostics/dec04_dataset_v2/sparse/0 && pwd -P)"
cd Phases/active
git fetch origin experiment/m4-phase291-reconstruction-foundation
git switch experiment/m4-phase291-reconstruction-foundation
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$d/phase291_320"
conda run -n splat_apple python "$p/test_phase294_camera_adapter.py" "$d/phase295_prepare_sh0.py"
conda run --no-capture-output -n splat_apple python "$d/run_phase295_control.py" --attest-m4 --out "results/phase291-320/phase295-$(date +%Y%m%d-%H%M%S).json"
```

The supervisor must own the advisory lease and check known project processes. It requires two readings at or below 35% at least two seconds apart, at least 20% free memory, four seconds settling, a 6 GiB cache, a 13 GiB observational allocator ceiling, and at most two million interactions. Each worker has the existing 900-second timeout. Leave an interrupted run intact. For an identical manifest, pass its artifact directory with --resume-from and choose a new output path. A failed seed is retained as a failed attempt; independently inspect the saved endpoint and private checkpoint before deciding to retry.

## CPU evidence commands

The local launcher's environment was inspected with system_profiler SPHardwareDataType, sw_vers, importlib.metadata.version and git status --short --branch. The active checkout's remote and HEAD were read with git remote -v and git rev-parse HEAD. The protected and selected sources were compared using git diff 4012b42 HEAD -- mlx_gs/training and SHA-256. The Phase 290 public audit set was verified with shasum -a 256 -c SHA256SUMS from qualification_evidence/phase261_290. The lease access probe used os.open(lease_path, os.O_RDWR) with no write or unlink. The launcher executes ps -axo pid=,ppid=,command= before GPU initialization.

Run the commands below from the active experiment checkout with private input locations set as above. PYCOLMAP_PYTHON means a CPU Python 3.11 interpreter with NumPy and the audited PyCOLMAP wheel available. Each output path must be new.

```zsh
study="$(cd ../../../triangle-splatting/pruning_diagnostics && pwd -P)"
legacy="$d/qualification_evidence/phase231_260/phase231_evaluation_manifest.json"
private_dir="$(mktemp -d)"
conda run -n splat_apple python "$p/freeze_bonsai_protocol.py" --study "$study" --images "$BONSAI_IMAGES_2" --legacy "$legacy" --out "$private_dir/protocol.json"
cmp "$private_dir/protocol.json" "$p/bonsai_protocol.json"
"$PYCOLMAP_PYTHON" "$p/p291_private_map_audit.py" "$study" "${BONSAI_IMAGES_2:h}"
python3 "$p/audit_phase287_recovery.py" results/phase261-290
for seed in 20402 20403 20404; do
  conda run -n splat_apple python "$d/phase295_prepare_sh0.py" --protocol "$p/bonsai_protocol.json" --sparse "$TRAIN_ONLY_SPARSE" --images "$BONSAI_IMAGES_2" --seed "$seed" --output "$private_dir/$seed"
done
"$PYCOLMAP_PYTHON" "$p/audit_phase294_prepared_cameras.py" --sparse "$TRAIN_ONLY_SPARSE" "$private_dir"/2040{2,3,4}
```

The two legacy diagnostics review_camera.py and audit_legacy_initializer.py run from the original project root containing Scenes, data and Phases/active. The first uses CPU PyCOLMAP. The second uses NumPy and SciPy and reads the private Phase 262 receipts. No production inputs are rewritten.

# Reproduce Splat-Apple adaptive training qualification

Use the separate `experiment/m4-phase201-adaptive-training` worktree on the qualified Apple M4. From its root, choose the local arm64 Python 3.13 environment with MLX 0.32.4, MLX-Metal 0.32.4 and NumPy 2.4.2. GPU launchers create isolated worker environments using the verified package cache from the forward qualification. For the real-scene commands set `SPLAT_SCENE_ROOT` to the directory containing the fixture trees, or use the default parent of the worktree. Fern and Bonsai need their original COLMAP `sparse/0` data and corresponding `images` subdirectories. Shared evidence records asset hashes and camera IDs. Local dataset installation remains under the owner's control.

The physical runners acquire the existing machine-wide lease and take two readings at or below 35% separated by at least two seconds. Each worker also checks at least 20% free system memory. The runner waits four seconds between consecutive workers under the lease. It never starts a worker with an invalid admission result. Use distinct output names. Resume using `--resume-from` with the prior `_artifacts` directory and an unchanged manifest.

```sh
B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python "$B/run_phase201_foundation.py" --stage 202 --attest-m4 --out my_phase202.json
python "$B/run_phase201_foundation.py" --stage 204 --attest-m4 --out my_phase204.json
python "$B/run_phase206_loss.py" --attest-m4 --out my_phase206.json
python "$B/run_phase207_tile_expansion.py" --attest-m4 --out my_phase207.json
python "$B/run_phase218_growth.py" --attest-m4 --out my_phase218.json
python "$B/run_phase225_training_repeat.py" --attest-m4 --out my_phase225.json
python "$B/run_phase226_integrated.py" --stage 226 --attest-m4 --out my_phase226.json
python "$B/run_phase226_integrated.py" --stage 227 --attest-m4 --out my_phase227.json
python "$B/run_phase226_integrated.py" --stage 228 --attest-m4 --out my_phase228.json
python "$B/run_phase229_training_install.py" --attest-m4 --out my_phase229.json
```

The CPU audit uses standard Python and needs neither the GPU nor real scene assets. The separate gradient reference and edit tests require NumPy.

```sh
E="$B/qualification_evidence/phase201_230"
python "$B/audit_adaptive_training.py" "$E/phase227_real_1.json" "$TMPDIR/phase227_audit.json"
python -m unittest discover -s tests -p test_gradient_reference.py
PYTHONPATH="$PWD" python "$B/test_population_remap.py"
```

Build the private training-only wheel locally. Use a fresh venv because the wheel supplies the `mlx_gs` Python namespace. The Phase 229 launcher independently tests the wheel loaded from its installed path.

```sh
training_build_dir="$(mktemp -d)"
python "$B/run_phase229_training_install.py" --build-local --out "$training_build_dir"
python -m venv "$training_build_dir/venv"
"$training_build_dir/venv/bin/python" -m pip install --no-index --find-links /path/to/verified/wheelhouse "$training_build_dir"/splat_apple_adaptive_training-*.whl
"$training_build_dir/venv/bin/python" -m pip check
```

The verified dependency wheelhouse must contain the arm64 CPython 3.13 distributions for MLX, MLX-Metal and NumPy listed in the [installed-package qualification](PHASE229_TRAINING_API_PACKAGING_AND_REPRODUCIBILITY.md). These commands leave the established forward wheel in its own environment. [Training API](ADAPTIVE_TRAINING_API.md)

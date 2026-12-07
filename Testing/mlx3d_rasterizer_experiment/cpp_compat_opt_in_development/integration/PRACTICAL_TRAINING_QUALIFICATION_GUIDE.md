# Reproduce the practical-training campaign

Run from the separate `experiment/m4-phase231-practical-training` worktree using the pinned Apple Silicon `splat_apple` environment. Set `SPLAT_SCENE_ROOT` if the Fern and Bonsai trees are outside their default sibling locations. Use fresh output names. Workers acquire the machine lease, reject known competing workloads, take two readings at or below 35% at least two seconds apart, require 20% free memory, and wait four seconds between workers. The GPU launchers use pinned disposable dependency environments. The two-million overlap cap, 6 GiB cache limit and 13 GiB allocator observation limit remain in place.

CPU and provenance commands:

```sh
B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python "$B/phase231_evaluation_manifest.py" --triangle-root '../triangle-splatting' --out phase231_manifest_local.json
PYTHONPATH="$PWD" python "$B/test_practical_checkpoint.py" -v
PYTHONPATH="$PWD" python "$B/test_practical_population_cpu.py" -v
python -m unittest discover -s tests -p test_gradient_reference.py
```

Physical qualification commands:

```sh
python "$B/run_phase231_foundation.py" --stage 232 --attest-m4 --out phase232_local.json
python "$B/run_phase231_foundation.py" --stage 233 --attest-m4 --out phase233_local.json
python "$B/run_phase231_foundation.py" --stage 234 --attest-m4 --out phase234_local.json
python "$B/run_phase236_target_loss.py" --attest-m4 --out phase236_local.json
python "$B/run_phase237_scene_target_cache.py" --attest-m4 --out phase237_local.json
python "$B/run_phase256_practical.py" --stage 256 --attest-m4 --out phase256_local.json
python "$B/run_phase256_practical.py" --stage 257 --attest-m4 --out phase257_local.json
python "$B/run_phase256_practical.py" --stage 258 --attest-m4 --out phase258_local.json
python "$B/run_phase259_practical_install.py" --attest-m4 --out phase259_local.json
```

Preserve an incomplete run and use a fresh output with `--resume-from` pointing to the previous `_artifacts` directory, provided its manifest is unchanged. The offline audit consumes completed worker reports and their original logs. It requires no local scene files.

```sh
python "$B/audit_practical_training.py" phase257_local.json phase257_audit.json
```

Create a private wheel with the existing verified dependency source. Its installed GPU smoke test is part of the separate Phase 259 launcher.

```sh
wheel_dir="$(mktemp -d)"
python "$B/run_phase259_practical_install.py" --build-local --out "$wheel_dir"
shasum -a 256 "$wheel_dir"/*.whl
```

Keep preview images, source images, geometry and checkpoint binaries local. Record operand identities, source, verification hashes and measured aggregates in the shared evidence archive.

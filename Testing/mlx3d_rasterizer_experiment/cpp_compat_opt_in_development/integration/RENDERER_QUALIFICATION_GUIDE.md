# Renderer qualification

Run from the separate CPP compatibility worktree. The caller Python starts isolated child processes. Fresh GPU phases create disposable pinned runtimes.

- Quick runs the CPU loader lifecycle and verifies source/default invariants. A quick PASS covers only those checks.
- Standard adds fail-closed aggregation of the retained Mac Phase 121–126 evidence.
- Extended adds fresh absent-dependency legacy execution, API contracts and the Phase 125 benchmark. Add repeated `--workload small|fullhd|highres` flags for diagnostics. Only the complete matrix can report full fresh qualification.

```sh
B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
conda run --no-capture-output -n splat_apple python "$B/run_renderer_qualification.py" --profile extended --run-dir phase131_m4_extended_1 --out phase131_extended_1.json
```

Resume using the same profile, workload flags and run directory, plus `--resume` and a fresh `--out` name. Manifest matching pins Git HEAD, script hashes, renderer digests, workloads and seeds. A checkpoint references a complete report and its hash. Interrupted experiments keep their attempt directories and restart as complete experiments, preserving the fixed seed and balanced process order. Reports from partial experiments are never pooled. A hard process kill can leave a .lock file. Confirm its PID has exited before moving that lock aside.

Extended checks system memory pressure before each fresh GPU phase, and the Phase 125 runner checks it before every workload worker. Existing GPU runners use fresh ioreg readings with a hard 30% ceiling. Phase 125 uses bounded cooldown, records readings, and exits incomplete if unavailable. Workloads run sequentially. The memory check is a conservative host reading rather than a guarantee against allocation failure.

A Phase 126 missing-evidence fixture exercises fail-closed reporting without GPU work. CHECKPOINT and report commands always use fresh output filenames.

## Experimental M4 candidate, Phases 150 and 154

Use the same experimental source snapshot and a fresh output name for each attempt. The launcher defaults to `splat_apple`. Set `SPLAT_CONDA_EXE` to an absolute executable path when Conda is unavailable on PATH.

```sh
B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
bash "$B/run_phase147_155.sh" integrated --out phase150_integrated_NEW.json
bash "$B/run_phase147_155.sh" profile --out phase154_policy_NEW.json
```

Resume with `--resume-from` and the artifact directory from the previous invocation, using a new `--out` name. Each parent holds the machine-wide lease and verifies two GPU readings at or below 30%, at least 20% free memory, and post-worker settling. See the [engineering report](SPLAT_APPLE_PHASE147_155_ENGINEERING_REPORT.md) for evidence and known limits.

## Final forward qualification campaign

Set `SPLAT_CONDA_EXE` if Conda is unavailable on PATH. For the local camera suite, set `SPLAT_SCENE_ROOT` to the root matching `phase166_scene_manifest.json`. Scene files stay outside the archived campaign.

```sh
B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
bash "$B/run_phase164_170.sh" 164 --out dense_NEW.json
bash "$B/run_phase164_170.sh" 166 --out real_NEW.json
bash "$B/run_phase164_170.sh" 167 --out soak_NEW.json
bash "$B/run_phase164_170.sh" 168 --out scale_NEW.json
bash "$B/run_phase164_170.sh" 169-build --out wheel_build_NEW.json
bash "$B/run_phase164_170.sh" 169 --out wheel_install_NEW.json --wheel wheel_build_NEW_artifacts/wheel/splat_apple_forward_experimental-0.1.0-py3-none-any.whl
```

Use a different output filename and `--resume-from` with the preceding state folder for an interrupted matrix. A completed sustained process is one checkpoint. Its segment files provide partial visibility and are not resumable into the same renderer state.

## Workload architecture campaign

Use a fresh path for each report. `SPLAT_SCENE_ROOT` may point at the verified local asset layout. The launcher defaults to `splat_apple` and accepts `SPLAT_CONDA_EXE`.

```sh
B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
bash "$B/run_phase171_180.sh" 171 --out history_NEW.json
bash "$B/run_phase171_180.sh" 180 --out architecture_NEW.json
```

Use `--resume-from` and a fresh report filename for incomplete workers. No partial persistent replay is treated as resumed renderer state.

## Adaptive capacity and GPU visibility campaign

Run each numbered phase under the machine-wide GPU lease in the experimental worktree. The launcher uses `SPLAT_CONDA_EXE`, `CONDA_EXE`, or `conda` on PATH and defaults to the `splat_apple` environment.

~~~sh
B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
bash "$B/run_phase183_190.sh" 183 --attest-m4 --out phase183_lifecycle_NEW.json
bash "$B/run_phase183_190.sh" 190 --attest-m4 --out phase190_contracts_NEW.json
~~~

The new workers require two consecutive GPU readings at or below 35% at least two seconds apart, at least 20% free memory, and post-worker settling. Use fresh output filenames and `--resume-from` for missing whole workers. Earlier 30% evidence retains its original gate. The existing Phase 170 local wheel retains its original package and hardware scope. [All phases and reproduction commands](SPLAT_APPLE_PHASE183_190_ENGINEERING_REPORT.md).

## Differentiable training campaign

Use the [training launcher and pinned installation instructions](EXPERIMENTAL_TRAINING.md). The training experiments use the machine-wide lease, two consecutive GPU readings at or below 35% at least two seconds apart, post-worker settling, and the 20% system-memory floor. Forward-only qualification and its historical thresholds are recorded in their original evidence.

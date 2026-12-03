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

## Phases 156–163 isolated qualification

From the campaign branch, use a fresh report name for each command. The launcher's caller defaults to `splat_apple`. Set `SPLAT_CONDA_EXE` when Conda is unavailable on PATH.

```sh
B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
bash "$B/run_phase156_163.sh" 156 --out phase156_sparse_NEW.json
bash "$B/run_phase156_163.sh" 157 --out phase157_moderate_NEW.json
bash "$B/run_phase156_163.sh" 158 --out phase158_rank_NEW.json
bash "$B/run_phase156_163.sh" 163 --out phase163_lifecycle_NEW.json
```

Resume from the preceding artifact directory with `--resume-from` and a new report name. The machine-wide GPU lease, two admission readings and free-memory check apply before every worker.

# Phase 339 installed prepared workflow, M4 gate

The wheel qualified on CPU has SHA-256 3933d3de7284be9b17c25fd1c1186b82ee5ab3e13872d2821f0f4531ebfab88e. Use an offline fresh CLI venv with only that distribution, four pinned dependencies and pip. Each worker verifies all 21 installed source files and starts an isolated Python interpreter from an unrelated empty directory with the inherited GPU lease. The harness runs separately and is excluded from the CLI interpreter's search path. Four serial workers use the unchanged machine-wide lease, two admission readings at or below 15% separated by at least two seconds, memory checks and cooldown. The physical smoke must match Phase 337 on the authenticated 256×192 Kitchen training-only 4,096-start fixture. No new training or evaluation split is selected.

Train to 121 uninterrupted, train a step-119 checkpoint, resume the latter for two more updates across the edit, then render the named training camera in another fresh process. Require full checkpoint byte identity to the archival results (including all 19 arrays), exact edit counts, frozen checkpoint/view/descriptor identity, and exact float32, decoded RGB and PNG hashes. Retain stdout/stderr/receipt digests, per-process observed wall times and RSS, plus original failures. Timing is diagnostic.

From the active checkout, using the splat_apple CPython 3.13 and the original verified wheel. PHASE339_PREPARED can select a restored identical Phase 336 input folder. The historical parent checks use only the durable audited evidence and prepared file digests.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
wheel=results/phase291-320/phase339-installed-20261209-163334/splat_apple_prepared_workflow-0.1.0.dev339-py3-none-macosx_14_0_arm64.whl
python "$d/run_phase339_installed_restart.py" --attest-m4 --wheel "$wheel" --out "results/phase291-320/phase339-installed-m4-$(date +%Y%m%d-%H%M%S).json"
```

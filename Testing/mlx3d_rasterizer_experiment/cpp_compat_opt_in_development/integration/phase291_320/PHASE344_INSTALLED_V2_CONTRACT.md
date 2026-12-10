# Private installed streamed training and corrected preview

Phase 344 uses a separate 0.2.0.dev344 wheel and fresh environment for the three module CLIs. Preserve the Phase 339 0.1.0.dev339 wheel and its CPU and M4 evidence. Freeze exact source only after the corrected-preview Phase 340 and streamed execution Phase 342 measurements pass review. The package allowlist contains the historical 21 module paths plus the streamed trainer and saturated packed-key tile planner. Use the original deterministic packer, two independent builds, the same four pinned dependency wheels and verified per-file Git bytes. All qualification remains private to Python 3.13 on macOS 26 arm64.

The CPU test installs with offline pip dependency resolution in a fresh venv from an unrelated empty cwd. Verify all files, metadata, clean preinstall absence, negative hash behavior, and positive v1 train, resume and preview validation. Validate v2 streamed inputs by reading all authenticated training shards and the versioned spill preview descriptor. Exercise all three exact-source unit-suite copies in temporary isolation. Include literal child provenance for all three public module commands.

The two GPU workers run serially with the shared machine-wide lease and the existing 15% two-reading admission ceiling. The first submits an authenticated, previously recorded high-resolution training checkpoint to the installed streamed trainer for the frozen continuation; its post-edit output must match the original Phase 342 reference training fields and checkpoint. The second runs the installed v2 public preview on the recorded two-Gaussian Phase 340 spill fixture. Require exact raw frame/PNG and decoded RGB comparisons with the independently qualified result, retaining original receipt and log identities. Neither worker opens dev or final images. Use fresh output paths for every attempt; retain original failures.

Every measured child runs the literal private-venv interpreter with -I -m and an empty working directory outside the checkout. A venv-local diagnostic observer records actual loaded project files at interpreter exit, including the -m module, and checks that module origins and sys.path omit the checkout. Verify imported file hashes against the immutable wheel manifest, the expected backend module for each worker, and a positive/negative probe control. The observer uses only the standard library. Its portable receipts record module identities rather than machine paths. It is a qualification aid and is excluded from the shipped wheel.

The published source commit is 8d0cc5c848ab1804cb5ab70a480f3a73877132d5. The builder resolves it first. The equivalent local evidence commit c22d09ba14b01ac996eee4ad63b01d08e0c60112 is admissible when the published commit is absent and the entire Git tree is 7a8257d72ef0af8cf98c260f8abccd6ab0d4bbdd. The packer additionally verifies each payload blob against the profile.

From the active checkout with the frozen private fixture directories in place, the CPU audit and M4 supervisor accept these commands. Use a fresh output directory and report for each run.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
archive=results/phase291-320/phase344-rebuild
python "$d/audit_phase344_installed_workflow.py" --private-dir "$archive" --out "$archive/cpu.json"
wheel="$archive/splat_apple_prepared_workflow-0.2.0.dev344-py3-none-macosx_14_0_arm64.whl"
python "$d/run_phase344_installed_v2.py" --attest-m4 --wheel "$wheel" --out results/phase291-320/phase344-installed-m4.json
```

# Private installed corrected SH0 training and preview

The private 0.3.0.dev352 wheel freezes 25 workflow modules from the exact Phase 345 Git tree. Resolve the published GitHub commit `97f8bf5fef623fa1133fdf821585aa3fb4d44e5f` if available. An equivalent local commit is admissible only when its entire tree matches `eb9d459bbf6791c409c90b0af83018a61b6ed402`. Verify each module and regression suite by digest. The local wheel remains distinct from the earlier Phase 339 and 344 wheels.

## CPU acceptance

Build twice independently. Require identical archive bytes. Check all 28 wheel members and RECORD, all 25 installed project modules, and all dependency pins. Install with offline dependency resolution in a fresh environment on CPython 3.13 and macOS 26 arm64. The wheel carries the macOS 26 arm64 tag and Python range 3.13 through the end of that series. Exercise pip resolution for macOS 26 arm64 with CPython 3.13. Require rejection for macOS 14 arm64, macOS 26 x86_64 and CPython 3.12 on macOS 26 arm64.

Execute literal isolated module invocations in an empty working directory outside the checkout. Run the exact CPU suites and historical v1 validation. For both authenticated Phase 345 fixtures, check corrected training and preview identity, descriptor, checkpoint, version and step. Require all 255 Kitchen targets and both synthetic targets to authenticate. Reject a corrected checkpoint supplied to the legacy streamed descriptor, a legacy checkpoint supplied to the corrected descriptor and a false corrected resume digest. Confirm the observer rejects an injected checkout search path.

## M4 acceptance

Two fresh installed CLI processes run serially under the shared machine-wide lease and the existing 15% two-reading admission rule. The offline venv contains the same dependency bytes and source inventory from the CPU receipt. An origin observer fingerprints actual module files loaded by each literal `-I -m` command. The Kitchen worker must load the installed corrected training core and corrected tile planner. The preview worker must load the installed corrected tile planner.

1. Resume the retained corrected Kitchen checkpoint at step 119 for two additional updates. Require the original edit, every non-timing field of the Phase 345 continuation receipt, exact model bytes against the independent uninterrupted run, and exact preview descriptor bytes. The model comparison includes all 19 tensors and run metadata.
2. Render the retained corrected 128-Gaussian spill checkpoint at step two. Require the same corrected renderer, checkpoint and frame hashes, interaction count, PNG file bytes and decoded 32 × 16 RGB as the independently verified Phase 345 native preview. Render timing and allocator measurements remain diagnostic.

Use authenticated retained training inputs only. No development, final or original source images are opened. Require distinct process identities, retained output receipts and origin digests. This experiment qualifies the installed workflow on the measured M4 fixture and environment.

## Reproduction

Use a fresh artifact directory and report from the active checkout. The private Phase 337, 341, 342 and 345 reference artifacts must be available, along with the exact cached dependency wheels.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p=results/phase291-320/phase352-build
python "$d/audit_phase352_installed_corrected.py" --private-dir "$p" --out "$p/cpu.json"
wheel="$p/splat_apple_prepared_workflow-0.3.0.dev352-py3-none-macosx_26_0_arm64.whl"
python "$d/run_phase352_installed_corrected.py" --attest-m4 --wheel "$wheel" --out results/phase291-320/phase352-m4.json
```

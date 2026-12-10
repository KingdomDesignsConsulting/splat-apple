# Phase 339 isolated prepared-workflow wheel

Freeze the two module entry points, deterministic SH0 backend and transitive selected Python sources from commit 52150b00a95b42dd8e9ed7c20f2b98ed445a911f. Build a separate private wheel with the deterministic Phase 229 packer and Phase 259 allowlist plus prepared_train.py, preview_checkpoint.py and training/deterministic_shape.py. Compare two independent builds byte for byte and audit all 21 installed modules. The historical setup.py (Torch), setup_mlx.py (nanobind native extension), and earlier private experiments retain their own identities.

Use macOS 26 on Apple Silicon and the qualified CPython 3.13 environment to build. The inherited wheel payload has a macOS 14 arm64 tag; the pinned MLX and MLX-Metal dependency wheels require macOS 26 arm64. Install only into a fresh virtual environment because historical experiments use the same mlx_gs namespace. Resolve the new wheel's four dependencies through pip offline using the exact numpy, pillow, mlx and mlx-metal wheel hashes from the original Bonsai runtime inventory. No project registry publication. Keep wheel bytes and prepared inputs private.

Before install, verify that the new isolated interpreter cannot import mlx_gs. After installation, run pip check, verify installation metadata, paths and hashes for every module, then invoke the two literal public commands using python -I -m from an empty working directory. Authenticate the Phase 336 Kitchen prepared data and Phase 337 resumed original checkpoint and preview descriptor. Check fresh/resume/preview validate-only outputs and a mismatched descriptor failure for each command. Run the existing CPU test suites from copies outside the project so their subprocess working directories cannot introduce the source checkout. The tests include blocked-MLX validation paths. Distinguish CPU validation and dependency checks from actual installed Metal training, restart, and render, which require a separate physical worker.

From the active checkout with the qualified splat_apple CPython 3.13 on PATH, choose a new private output directory. The auditor leaves the built wheel and a portable receipt. Its test environment and duplicated temporary wheel expire at completion. --prepared-dir and --resumed-dir can point to restored copies of the two pinned local Phase 336/337 artifacts.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
private=results/phase291-320/phase339-installed-$(date +%Y%m%d-%H%M%S)
python "$d/audit_phase339_installed_workflow.py" --private-dir "$private" --out "$private/receipt.json"
```

The two literal public commands are `python -I -m mlx_gs.prepared_train` and `python -I -m mlx_gs.preview_checkpoint`. This opt-in distribution does not include the legacy raw native extension, the Torch package, or the independent MLX3D forward backend.

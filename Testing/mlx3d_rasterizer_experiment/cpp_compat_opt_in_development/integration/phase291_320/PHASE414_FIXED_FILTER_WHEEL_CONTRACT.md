# Phase 414 · Private fixed-filter wheel CPU qualification

Authenticate the independent Phase 412 and Phase 413 native receipts and their frozen sources before building. Require the Phase 412 exactness, jitter and cost gates and Phase 413 Room recovery and preview gates. Keep the existing Phase 404 wheel and installed control unchanged.

Derive private 0.5.0.dev414 from Phase 404 wheel cf4e257150d466a115a1659933c133b69626db9b882065ea6d1f1151e71c2f90, verified against CPU receipt 4c41711554a3d5cf355a730a211e632c999ffe24ff84f8c0c95005c16985f7f1. Preserve all 34 project modules byte for byte and add only the explicit fixed-filter trainer and self-contained payload. Keep the same platform, dependency pins, tile shader and compact three-lane pullback. Bind the four generated fixed-filter shaders and payload to the qualified Phase 409 source. Do not ship checkout code paths, observers, images or receipts.

## Acceptance

Two independent builds must produce identical wheel bytes. Verify exact file inventory, metadata, RECORD and original wheel hash. Install offline into a fresh isolated environment under the origin observer. Verify installed-only imports and matching validation receipts on the authenticated Kitchen prefix and 255 training views for the original and opt-in routes. Require fail-closed behavior for payload changes, wrong descriptor hash, unsupported geometry and a native request without an inherited lease. No native calls, training, raw, development or final image reads. Keep the wheel, install logs and receipts local. This gate establishes CPU packaging only.

## Reproduction

Use the Phase 412 pinned environment from Phases/active. Use fresh private paths and bind the independently reviewed original supervisors.

```sh
umask 077
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE414_P412_REPORT="$p/phase412-kitchen-20261214-083443.json"
export PHASE414_P413_REPORT="$p/phase413-room-20261214-084636.json"
run_id="$(date -u +%Y%m%d-%H%M%S)"
wheel_dir="$p/phase414-fixed-wheel-$run_id"
python -B "$d/build_phase414_fixed_filter_wheel.py" --cpu-plan
python -B "$d/build_phase414_fixed_filter_wheel.py" --wheel-dir "$wheel_dir"
python -B "$d/audit_phase414_installed_fixed_filter.py" --wheel "$wheel_dir/splat_apple_prepared_workflow-0.5.0.dev414-py3-none-macosx_26_0_arm64.whl" --out "$p/phase414-fixed-installed-cpu-$run_id.json"
```

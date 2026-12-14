# Phase 404 · Private subgroup-tile wheel CPU qualification

Build eligibility requires the independently reviewed Phase 403 supervisor digest on the builder's allowlist, six fresh authenticated workers from the original campaign directory, closed shared lease, unchanged runtime source hashes and recomputed exactness, cost and jitter passes. The earlier isolated shader screen is insufficient. Record the exact supervisor hash used during build and audit. This phase covers wheel reproducibility and CPU validation only.

Derive the private `0.5.0.dev404` wheel from the fixed Phase 390 archive at SHA-256 `6fa7a8977aaa3ad05429035eaf1902ff03698c0e254061d59b1af71f1ec3b580`. Preserve all 32 original project module bytes, the platform tag and dependency requirements. Add the explicit `mlx_gs.prepared_train_subgroup_tiles` entry and a pure-Python payload that embeds the exact Phase 401 candidate tile source and Metal header. The build validates the Phase 401 generator's source hashes. Runtime validates and compiles the embedded bytes from its installed package.

| Frozen component | SHA-256 |
| --- | --- |
| Phase 401 source module | `c44e79d00cabf831e59cc19076a60d24de0a192d7ea131be4a4deb22fd3ff615` |
| Exact candidate tile source | `fa1b608ae8f8564058569035fc9491190f05e0f970165f0f4ffa7eace20991ca` |
| Exact Metal header | `275a0d6905a5f0d71c6983b8ea8c1acb3881d805d6975f2112547a78f8a34375` |
| Generated installed payload module | `b560bfed3e1724c6da429715918468685262d12bbbfde61e7c5cca7d61861219` |

The opt-in keeps the Phase 401 kernel name, input order and partial output. It preserves the factor and reducer kernels and delegates to the existing Phase 390 trainer and compact loss. During an explicit native launch it requires the existing lease before MLX import, verifies the corrected backward function refers to the installed kernel factory, and switches the tile component only while the command runs. The stock and Phase 390 module paths and commands retain their existing behavior. No checkout modules, diagnostic kernels, report files or fixture paths are embedded in the installed runtime.

## Acceptance

Rebuild twice with exact wheel bytes, verify module inventory, platform metadata, wheel RECORD and Phase 390 baseline identity before and after audit. Install the candidate in a fresh private offline Python environment with the existing origin observer. Use only CPU validation on the authenticated step-119 Kitchen prefix and prepared/descriptor inputs, and require equal stock, Phase 390 and new opt-in validation receipts for all 255 views. Independently verify the installed shader/header bytes and the corrected backward's lookup of the scoped kernel factory. Refuse an altered installed shader under validate-only, a mismatched descriptor, and a native request without inherited lease. Record the isolated import provenance. No development or final image reads.

The CPU wiring check inspects the installed syntax tree. Actual tile dispatch, installed native continuation and preview are a separate qualification gate. Do not infer native runtime behavior from artifact reproducibility or CPU validation.

## Reproduction

Run from `Phases/active` in the pinned `splat_apple` CPython 3.13.15 environment after independent review of the Phase 403 supervisor.

```sh
set -eu
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
phase403_report="$p/phase403-kitchen-20261211-230547.json"
phase403_sha256="f3e9a6954a14a45996b90266c2cf722fe9401e93a07f9975832397f5c93b8568"
run_id="$(date -u +%Y%m%d-%H%M%S)"
wheel_dir="$p/phase404-subgroup-wheel-$run_id"
umask 077
python -B "$d/build_phase404_subgroup_tiles_wheel.py" --cpu-plan
python -B "$d/build_phase404_subgroup_tiles_wheel.py" --wheel-dir "$wheel_dir" \
  --phase403-report "$phase403_report" --phase403-report-sha256 "$phase403_sha256"
python -B "$d/audit_phase404_installed_subgroup_tiles.py" \
  --wheel "$wheel_dir/splat_apple_prepared_workflow-0.5.0.dev404-py3-none-macosx_26_0_arm64.whl" \
  --phase403-report "$phase403_report" --phase403-report-sha256 "$phase403_sha256" \
  --out "$p/phase404-subgroup-installed-cpu-$run_id.json"
```

Use `--base-wheel` or `PHASE404_BASE_WHEEL` for an authenticated relocated Phase 390 archive. Use `--results-root` on the auditor for relocated Kitchen CPU inputs. The Phase 403 supervisor and marker checks require the original campaign directory on this host. Keep wheels, receipts and fixture data private. [Phase 401 source contract](PHASE401_KITCHEN_SUBGROUP_LIVENESS_CONTRACT.md) · [Phase 390 installed baseline](PHASE390_INSTALLED_COMPACT_LOSS_RESULTS.md)

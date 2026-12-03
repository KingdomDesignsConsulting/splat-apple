#!/usr/bin/env bash
set -euo pipefail
set -x
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
conda_exe=${SPLAT_CONDA_EXE:-${CONDA_EXE:-}}
if [ -z "$conda_exe" ]; then
    conda_exe=$(command -v conda) || { echo "Set SPLAT_CONDA_EXE to the Conda executable" >&2; exit 2; }
fi
phase=${1:-}
case "$phase" in
    164) runner=run_phase164_dense.py; options=(--attest-m4) ;;
    166|167|168) runner=run_phase166_168_workloads.py; options=(--attest-m4 --phase "$phase") ;;
    169-build) runner=run_phase169_install.py; options=(--build) ;;
    169) runner=run_phase169_install.py; options=(--attest-m4) ;;
    *) echo "Usage: $0 {164|166|167|168|169-build|169} --out PATH [runner options]" >&2; exit 2 ;;
esac
shift
exec "$conda_exe" run --no-capture-output -n "${SPLAT_CONDA_ENV:-splat_apple}" \
    python "$script_dir/$runner" "${options[@]}" "$@"

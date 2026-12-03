#!/usr/bin/env bash
# Launch from any directory. Override SPLAT_CONDA_EXE or SPLAT_CONDA_ENV if needed.
set -euo pipefail
set -x
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
if [ -n "${SPLAT_CONDA_EXE:-}" ]; then
    conda_exe=$SPLAT_CONDA_EXE
elif [ -n "${CONDA_EXE:-}" ]; then
    conda_exe=$CONDA_EXE
else
    conda_exe=$(command -v conda) || { echo "Set SPLAT_CONDA_EXE to the Conda executable" >&2; exit 2; }
fi
case "${1:-}" in
    integrated) runner=run_phase150_integrated.py ;;
    profile) runner=run_phase154_policy_comparison.py ;;
    *) echo "Usage: $0 {integrated|profile} --out PATH [--resume-from artifacts]" >&2; exit 2 ;;
esac
shift
exec "$conda_exe" run --no-capture-output -n "${SPLAT_CONDA_ENV:-splat_apple}" python "$script_dir/$runner" --attest-m4 "$@"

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
    156|157) runner=run_phase156_157_isolated.py; phase_args=(--phase "$phase") ;;
    158) runner=run_phase158_rank_width.py; phase_args=() ;;
    163) runner=run_phase159_163_lifecycle.py; phase_args=() ;;
    *) echo "Usage: $0 {156|157|158|163} --out PATH [--resume-from artifacts]" >&2; exit 2 ;;
esac
shift
exec "$conda_exe" run --no-capture-output -n "${SPLAT_CONDA_ENV:-splat_apple}" \
    python "$script_dir/$runner" --attest-m4 ${phase_args[@]+"${phase_args[@]}"} "$@"

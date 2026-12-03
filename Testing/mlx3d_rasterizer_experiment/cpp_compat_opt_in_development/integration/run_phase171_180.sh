#!/usr/bin/env bash
set -euo pipefail
set -x
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
conda_exe=${SPLAT_CONDA_EXE:-${CONDA_EXE:-}}
if [ -z "$conda_exe" ]; then
    conda_exe=$(command -v conda) || { echo "Set SPLAT_CONDA_EXE to the Conda executable" >&2; exit 2; }
fi
case "${1:-}" in
    171) runner=run_phase171_history.py ;;
    180) runner=run_phase175_180_architecture.py ;;
    *) echo "Usage: $0 {171|180} --out PATH [--resume-from DIR]" >&2; exit 2 ;;
esac
shift
exec "$conda_exe" run --no-capture-output -n "${SPLAT_CONDA_ENV:-splat_apple}" \
    python "$script_dir/$runner" --attest-m4 "$@"

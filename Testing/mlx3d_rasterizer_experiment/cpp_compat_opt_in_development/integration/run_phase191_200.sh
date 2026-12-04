#!/usr/bin/env bash
set -euo pipefail
set -x
folder=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
phase=${1:?Select 192, 195 or 200 and supply --attest-m4 and --out}
shift
case "$phase" in
    192) runner=run_phase192_training.py ;;
    195) runner=run_phase195_gradients.py ;;
    200) runner=run_phase200_training.py ;;
    *) printf 'Unknown training qualification phase %s\n' "$phase" >&2; exit 2 ;;
esac
conda=${SPLAT_CONDA_EXE:-${CONDA_EXE:-}}
if [[ -z "$conda" ]]; then
    conda=$(command -v conda)
fi
exec "$conda" run --no-capture-output -n "${SPLAT_CONDA_ENV:-splat_apple}" \
    python "$folder/$runner" "$@"

#!/usr/bin/env bash
set -euo pipefail
set -x

folder=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
phase=${1:?Choose a phase from 183 to 190, then pass --attest-m4 and --out}
shift
extra=()
case "$phase" in
  183) program=run_phase183_preflight_lifecycle.py ;;
  184) program=run_phase184_history_attribution.py ;;
  185) program=run_phase185_adaptive_capacity.py ;;
  186) program=run_phase186_scene_transitions.py ;;
  187)
    program=run_phase187_188_gpu_geometry.py
    extra=(--step "$phase")
    ;;
  188) program=run_phase188_compaction_transfer.py ;;
  189) program=run_phase189_exact_culling.py ;;
  190) program=run_phase190_final_contracts.py ;;
  *) printf 'Unknown phase %s\n' "$phase" >&2; exit 2 ;;
esac

conda=${SPLAT_CONDA_EXE:-${CONDA_EXE:-}}
if [[ -z "$conda" ]]; then
  conda=$(command -v conda)
fi
exec "$conda" run --no-capture-output -n "${SPLAT_CONDA_ENV:-splat_apple}" \
  python "$folder/$program" ${extra[@]+"${extra[@]}"} "$@"

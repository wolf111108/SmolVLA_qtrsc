#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export VLA_GOAL_POLICY=pi05
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=${MUJOCO_GL:-egl}
runner=experiments/2026-11-09_phaseL_int8-goal/scripts
python_bin=${PYTHON:-python}
command=${1:-quick}

case "$command" in
  phaseq)
    shift
    exec "$python_bin" experiments/2026-12-03_pi05-goal/phaseq.py "$@"
    ;;
  quick|full)
    export PI05_QUICK=0
    stage=eval
    if [[ $command == quick ]]; then export PI05_QUICK=1; stage=smoke; fi
    "$python_bin" "$runner/run_arm.py" preflight
    "$python_bin" "$runner/run_arm.py" prepare
    for arm in a8w8 a8w4_expert; do
      "$python_bin" "$runner/run_arm.py" calibrate --arm "$arm"
    done
    for arm in baseline a8w8 a8w4_expert; do
      options=()
      if [[ $command == quick && $arm == a8w4_expert ]]; then options+=(--bg); fi
      "$python_bin" "$runner/run_arm.py" "$stage" --arm "$arm" "${options[@]}"
    done
    exec "$python_bin" "$runner/summarize.py"
    ;;
  preflight|prepare|calibrate|smoke|eval) exec "$python_bin" "$runner/run_arm.py" "$@" ;;
  summary) exec "$python_bin" "$runner/summarize.py" ;;
  *) echo "Usage: $0 {phaseq|quick|full|preflight|prepare|calibrate|smoke|eval|summary} [--arm ARM] [--bg]" >&2; exit 2 ;;
esac

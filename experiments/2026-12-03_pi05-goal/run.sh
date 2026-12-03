#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export VLA_GOAL_POLICY=pi05
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=${MUJOCO_GL:-egl}
runner=experiments/2026-11-09_phaseL_int8-goal/scripts
python_bin=${PYTHON:-python}
command=${1:-quick}

# matrix full: four 0.1%-outlier, per-output-channel INT arms and the raw baseline.
# matrix quick: identical arms, one calibration demo and one Goal task-0 episode.
export PI05_KV_MATRIX=0
if [[ $command == matrix ]]; then
  shift
  export PI05_KV_MATRIX=1
  command=${1:-full}
  if [[ $command == phaseq ]]; then echo "Use phaseq outside matrix mode" >&2; exit 2; fi
fi

case "$command" in
  phaseq)
    shift
    exec "$python_bin" experiments/2026-12-03_pi05-goal/phaseq.py "$@"
    ;;
  quick|full)
    export PI05_QUICK=0
    stage=eval
    if [[ $command == quick ]]; then export PI05_QUICK=1; stage=smoke; fi
    arms=(a8w8 a8w4_expert)
    resume=()
    if [[ $PI05_KV_MATRIX == 1 ]]; then
      arms=(kv8_a8w8 kv8_a8w4 kv4_a8w4 kv4_a4w4)
      resume=(--resume)
    fi
    "$python_bin" "$runner/run_arm.py" preflight
    "$python_bin" "$runner/run_arm.py" prepare "${resume[@]}"
    for arm in "${arms[@]}"; do
      "$python_bin" "$runner/run_arm.py" calibrate --arm "$arm" "${resume[@]}"
    done
    for arm in baseline "${arms[@]}"; do
      options=()
      if [[ $command == quick && $arm == a8w4_expert ]]; then options+=(--bg); fi
      "$python_bin" "$runner/run_arm.py" "$stage" --arm "$arm" "${resume[@]}" "${options[@]}"
    done
    exec "$python_bin" "$runner/summarize.py"
    ;;
  preflight|prepare|calibrate|smoke|eval) exec "$python_bin" "$runner/run_arm.py" "$@" ;;
  summary) exec "$python_bin" "$runner/summarize.py" ;;
  *) echo "Usage: $0 [matrix] {phaseq|quick|full|preflight|prepare|calibrate|smoke|eval|summary} [--arm ARM] [--bg]" >&2; exit 2 ;;
esac

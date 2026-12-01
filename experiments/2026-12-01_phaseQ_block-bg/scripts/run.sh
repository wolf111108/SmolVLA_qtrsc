#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/../../.."
export PYTHONPATH="$PWD/src:$PWD/lerobot_current/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
exec "${PYTHON:-python}" "$here/run.py" "$@"

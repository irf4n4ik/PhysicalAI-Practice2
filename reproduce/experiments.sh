#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 1 ]]; then echo "Usage: $0 COURSE_CHECKOUT [NUM_ENVS]" >&2; exit 64; fi
cd -- "$1"
shift
test -f train.py
mkdir -p logs/windows_work
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda WANDB_MODE=disabled PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD"
PY="${PYTHON_BIN:-python}"
ENVS="${1:-4096}"
run() {
  local name="$1" num_envs="$2" max_iters="$3"; shift 3
  local log="logs/windows_work/$name.log" last=$((max_iters - 1))
  if [ ! -s "logs/$name/model_$last.pt" ]; then
    if [ -e "$log" ] || [ -d "logs/$name" ]; then
      echo "$(date -Is) PREVIOUS_UNFINISHED $name -- not overwriting"; return 1
    fi
    echo "$(date -Is) START $name num_envs=$num_envs max_iters=$max_iters"
    "$PY" "$HERE/train_variant.py" --device cuda:0 --num_envs "$num_envs" --max_iters "$max_iters" --seed 1 --exp_name "$name" "$@" > "$log" 2>&1
    test -s "logs/$name/model_$last.pt"
    echo "$(date -Is) END_TRAINING $name"
  else
    echo "$(date -Is) ALREADY_COMPLETE $name"
  fi
  if [ ! -s "logs/$name/evaluation_seed42_51.json" ]; then
    if JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 "$PY" "$HERE/evaluate.py" "logs/$name/model_$last.pt" > "logs/windows_work/${name}_evaluation.log" 2>&1; then
      echo "$(date -Is) END_EVALUATION $name"
    else
      echo "$(date -Is) EVALUATION_FAILED $name -- continuing with next training"
    fi
  fi
}
prefix="win${ENVS}"
run "${prefix}_baseline" "$ENVS" 1001
run "${prefix}_max_iters_500" "$ENVS" 500
run "${prefix}_box_target_40" "$ENVS" 1001 --reward-component box_target --reward-weight 40
run "${prefix}_qpos_30" "$ENVS" 1001 --reward-component robot_target_qpos --reward-weight 30
run "${prefix}_floor_2_5" "$ENVS" 1001 --reward-component no_floor_collision --reward-weight 2.5

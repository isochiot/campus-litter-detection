#!/usr/bin/env bash
# Hold the selected 640 weights fixed; only the high-resolution stage is replicated.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
py="${PYTHON:-python}"
device="${DEVICE:-0}"
for job in e9_tta e9_seed43 e9_seed43_tta e9_seed44 e9_seed44_tta; do
    if [[ "$job" != *_tta && ! -s "runs/extended/$job/training.json" ]]; then
        echo "$(date -Is) Training $job"
        [[ ! -e "runs/extended/$job" ]] || { echo "Incomplete or running job $job" >&2; exit 1; }
        "$py" -u tools/train_extended.py "$job" --device "$device" >"runs/extended/$job.log" 2>&1 || { tail -c 1300 "runs/extended/$job.log"; exit 1; }
    fi
    echo "$(date -Is) Evaluating $job"
    "$py" -u tools/eval_extended.py "$job" --device "$device" >"runs/extended/${job}_eval.log" 2>&1 || { tail -c 1300 "runs/extended/${job}_eval.log"; exit 1; }
done

#!/usr/bin/env bash
# From the frozen data to the published experiment tables. Run one GPU job at a time.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python_bin="${PYTHON:-python}"
device="${DEVICE:-0}"
mkdir -p runs/final weights
if [[ ! -f weights/yolo11n.pt ]]; then
    curl -fLsS --retry 3 https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -o weights/yolo11n.pt.part
    echo '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1  weights/yolo11n.pt.part' | sha256sum -c -
    mv weights/yolo11n.pt.part weights/yolo11n.pt
fi
"$python_bin" tools/prepare_final.py
"$python_bin" tools/audit_taco.py
if [[ ! -f data/campus/data.yaml ]]; then
    "$python_bin" tools/prepare_campus.py
fi
for job in source high p2 control ten adapt adapt_high; do
    if [[ -f "runs/final/$job/training.json" && -f "runs/final/$job/weights/best.pt" ]]; then
        echo "Using completed training run $job"
    else
        "$python_bin" -u tools/train_final.py "$job" --device "$device" | tee "runs/final/$job.log"
    fi
done
"$python_bin" tools/predict_final.py --device "$device"
"$python_bin" tools/analyze_final.py
"$python_bin" tools/check_final.py
"$python_bin" tools/figures_final.py

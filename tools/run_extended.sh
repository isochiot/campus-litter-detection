#!/usr/bin/env bash
# Continue from the existing final study; each stage is separately restartable.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
py="${PYTHON:-python}"
device="${DEVICE:-0}"
runs="runs/extended"
out="results/extended"
mkdir -p "$runs" "$out"
run_job() {
    local job=$1
    local log="$runs/$job.log"
    if [[ ! -s "$runs/$job/training.json" || ! -s "$runs/$job/weights/best.pt" ]]; then
        if [[ -d "$runs/$job" ]]; then
            echo "Incomplete or running job at $runs/$job. See $log." >&2
            return 1
        fi
        echo "$(date -Is) Training $job"
        "$py" -u tools/train_extended.py "$job" --device "$device" >"$log" 2>&1 || { tail -c 1500 "$log"; return 1; }
    fi
}
score_cases() {
    local name
    for name in "$@"; do
        if [[ ! -s "$out/scores/$name.json" || ! -s "$out/predictions/${name}_test.npz" ]] ||
            ! "$py" - "$name" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path("results/extended/predictions")/(sys.argv[1]+".json")
if not p.exists():
    raise SystemExit(1)
meta=json.loads(p.read_text())
w=Path(meta['weights'])
raise SystemExit(int(not w.exists() or meta['sha256']!=hashlib.sha256(w.read_bytes()).hexdigest()))
PY
        then
            echo "$(date -Is) Evaluating $name"
            local log="$runs/${name}_eval.log"
            "$py" -u tools/eval_extended.py "$name" --device "$device" >"$log" 2>&1 || { tail -c 1500 "$log"; return 1; }
        fi
    done
}

run_job e7_n100
score_cases e7_n100
if [[ ! -f weights/yolo11s.pt ]]; then
    curl -fLsS --retry 3 https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt -o weights/yolo11s.pt.part
    echo '85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5  weights/yolo11s.pt.part' | sha256sum -c -
    mv weights/yolo11s.pt.part weights/yolo11s.pt
fi
run_job e8_s100
score_cases e8_s100 e7_up e8_up
"$py" tools/plot_extended.py
run_job e9_high
score_cases e9_high e9_down
[[ -s data/ext_tiles/data.yaml ]] || "$py" tools/prepare_tiles.py
run_job control20
run_job e10_tiles
score_cases control20 e10_tiles e10_control_slice e10_tiles_slice
run_job e11_p2
score_cases e11_p2
[[ -s data/ext_paste/data.yaml ]] || "$py" tools/prepare_paste.py
run_job e12_paste
score_cases e12_paste
[[ -s data/ext_neg/data.yaml ]] || "$py" tools/prepare_negatives.py
run_job e13_neg
score_cases e13_neg
[[ -s data/ext_joint/data.yaml && -s data/e5_broad/data.yaml ]] || "$py" tools/prepare_joint.py
mkdir -p "$out/ground_truth/e5_broad"
cp data/e5_broad/gt_coco_*.json "$out/ground_truth/e5_broad/"
run_job e14_joint
score_cases e14_joint e14_campus
run_job e15_broad
score_cases e15_broad
score_cases e16_n_fp16 e16_s_fp16 e16_high_fp16
echo "$(date -Is) All extended jobs complete."

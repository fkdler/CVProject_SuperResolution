#!/usr/bin/env bash
set -euo pipefail
work=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
formal=/home/ma-user/work/stage6_01_formal_20261130
smoke=/home/ma-user/work/stage6_03_overlap_20261201
project="$smoke/drct_ms"
dataset="$formal/div2k"
cd "$work"
export PYTHONPATH="$project:$project/src${PYTHONPATH:+:$PYTHONPATH}"
trap 'status=$?; date -Is > finished.txt; npu-smi info > after-npu.log 2>&1 || true; printf "%s\n" "$status" > workflow.exit' EXIT
date -Is > started.txt
npu-smi info > before-npu.log
test "$(cat "$smoke/workflow.exit")" = 0
cp "$smoke/parity.json" parity.json
sha256sum "$project/configs"/stage6_03_*.json > plan-sha256.txt
for name in baseline same_window overlap; do
    mkdir "$name"
done

group() (
    set -euo pipefail
    local name=$1 device=$2
    export ASCEND_RT_VISIBLE_DEVICES="$device"
    cd "$work/$name"
    local plan="$project/configs/stage6_03_$name.json"
    python -u -m tools.experiment train --plan "$plan" --dataset "$dataset" --until-step 256 \
        --output "$PWD/train" > train.log 2>&1
    python -u -m tools.experiment evaluate --plan "$plan" --dataset "$dataset" --split div2k-valid \
        --checkpoint "$PWD/train/ema.ckpt" --conv-backend matmul_chunked --self-ensemble single \
        --output "$PWD/validation" > validation.log 2>&1
)

(group baseline 0 && group same_window 0) &
left=$!
group overlap 1 &
right=$!
left_status=0
right_status=0
wait "$left" || left_status=$?
wait "$right" || right_status=$?
printf "baseline_same_window=%s overlap=%s\n" "$left_status" "$right_status" > group-status.txt
test "$left_status" = 0 && test "$right_status" = 0
python -S audit.py "$work" "$formal/official/validation/report.json"

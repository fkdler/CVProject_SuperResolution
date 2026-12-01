#!/usr/bin/env bash
set -euo pipefail
work=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
formal=/home/ma-user/work/stage6_01_formal_20261130
project="$work/drct_ms"
dataset="$formal/div2k"
cd "$work"
export PYTHONPATH="$project:$project/src${PYTHONPATH:+:$PYTHONPATH}"
trap 'status=$?; date -Is > finished.txt; npu-smi info > after-npu.log 2>&1 || true; printf "%s\n" "$status" > workflow.exit' EXIT
date -Is > started.txt
npu-smi info > before-npu.log

for group in baseline same_window overlap; do
    mkdir "$group"
done
parity() (
    set -euo pipefail
    local group=$1 device=$2
    shift 2
    cd "$work/$group"
    export ASCEND_RT_VISIBLE_DEVICES="$device"
    python -u -m tools.verify_overlap_attention --plan "$project/configs/stage6_03_$group.json" \
        --dataset "$dataset" --output parity.json "$@" > parity.log 2>&1
)
parity baseline 0 --check-visibility
parity same_window 0
parity overlap 0
python -S audit.py "$work" parity

smoke() (
    set -euo pipefail
    local group=$1 device=$2
    cd "$work/$group"
    export ASCEND_RT_VISIBLE_DEVICES="$device"
    local plan="$project/configs/stage6_03_$group.json"
    python -u -m tools.experiment train --plan "$plan" --dataset "$dataset" --until-step 2 \
        --output "$PWD/train" > train.log 2>&1
    python -u -m tools.verify_overlap_attention --plan "$plan" --dataset "$dataset" \
        --checkpoint "$PWD/train/ema.ckpt" --output ema-readback.json > ema-readback.log 2>&1
)
date -Is > smoke-started.txt
(smoke baseline 0 && smoke same_window 0) &
left=$!
smoke overlap 1 &
right=$!
left_status=0
right_status=0
wait "$left" || left_status=$?
wait "$right" || right_status=$?
printf "baseline_same_window=%s overlap=%s\n" "$left_status" "$right_status" > group-status.txt
test "$left_status" = 0 && test "$right_status" = 0
python -S audit.py "$work" smoke

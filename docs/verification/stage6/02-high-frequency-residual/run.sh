#!/usr/bin/env bash
set -euo pipefail
work=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project="$work/drct_ms"
formal=/home/ma-user/work/stage6_01_formal_20261130
cd "$work"
export PYTHONPATH="$project:$project/src${PYTHONPATH:+:$PYTHONPATH}"
trap 'status=$?; date -Is > finished.txt; npu-smi info > after-npu.log 2>&1 || true; printf "%s\n" "$status" > workflow.exit' EXIT
date -Is > started.txt
npu-smi info > before-npu.log

for group in baseline plain highpass; do
    mkdir "$group"
    (
        cd "$group"
        export ASCEND_RT_VISIBLE_DEVICES=0
        python -m tools.verify_detail_residual --plan "$project/configs/stage6_02_$group.json" \
            --dataset "$formal/div2k" --output parity.json
    ) > "$group/parity.log" 2>&1
done
python -S audit.py verify "$work"
date -Is > training-started.txt

group() (
    set -euo pipefail
    local name=$1 device=$2
    export ASCEND_RT_VISIBLE_DEVICES="$device"
    cd "$work/$name"
    local plan="$project/configs/stage6_02_$name.json"
    python -m tools.experiment train --plan "$plan" --dataset "$formal/div2k" --output "$PWD/train" > train.log 2>&1
    python -m tools.experiment evaluate --plan "$plan" --dataset "$formal/div2k" --checkpoint "$PWD/train/ema.ckpt" \
        --conv-backend matmul_chunked --output "$PWD/validation" > validation.log 2>&1
)

(group baseline 0 && group plain 0) &
left=$!
group highpass 1 &
right=$!
left_status=0
right_status=0
wait "$left" || left_status=$?
wait "$right" || right_status=$?
printf "baseline_plain=%s highpass=%s\n" "$left_status" "$right_status" > group-status.txt
test "$left_status" = 0 && test "$right_status" = 0
python -S audit.py compare "$work" "$formal/official/validation/report.json"

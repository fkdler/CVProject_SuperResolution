#!/usr/bin/env bash
set -euo pipefail
work=/home/ma-user/work/stage6_01_formal_20261130
project="$work/drct_ms"
export PYTHONPATH="$project:$project/src:${PYTHONPATH:-}"
cd "$work"
date -Is > workflow-start.txt
while [[ ! -s archives/train_hr.ranges.zip || ! -s archives/train_lr.ranges.zip ]]; do
    sleep 10
done
python -u -S prepare_data.py > prepare.log 2>&1
sha256sum div2k/manifest.json > dataset-sha256.txt
sha256sum drct_ms/tools/experiment.py drct_ms/src/drct_ms/models/drct.py drct_ms/configs/stage6_01_formal_*.json > source-sha256.txt
npu-smi info > training-start-npu.log
date -Is > training-start.txt

group() (
    set -euo pipefail
    name=$1
    export ASCEND_RT_VISIBLE_DEVICES="$2"
    mkdir "$work/$name"
    cd "$work/$name"
    plan="$project/configs/stage6_01_formal_$name.json"
    python -m tools.experiment train --plan "$plan" --dataset "$work/div2k" --until-step 500 --output "$PWD/step500" > step500.log 2>&1
    python -m tools.experiment train --plan "$plan" --dataset "$work/div2k" --until-step 1000 --resume "$PWD/step500/step_000500.ckpt" --output "$PWD/step1000" > step1000.log 2>&1
    python -m tools.experiment evaluate --plan "$plan" --dataset "$work/div2k" --checkpoint "$PWD/step1000/ema.ckpt" --conv-backend matmul_chunked --output "$PWD/validation" > validation.log 2>&1
)

group baseline 0 &
b=$!
group candidate 1 &
c=$!
printf "%s %s\n" "$b" "$c" > workflow-pids.txt
br=0; cr=0
wait "$b" || br=$?
wait "$c" || cr=$?
printf "baseline=%s candidate=%s\n" "$br" "$cr" > group-status.txt
test "$br" = 0 && test "$cr" = 0 || exit 4
mkdir "$work/official"
cd "$work/official"
export ASCEND_RT_VISIBLE_DEVICES=0
python -m tools.experiment evaluate --plan "$project/configs/stage6_01_formal_baseline.json" --dataset "$work/div2k" --conv-backend matmul_chunked --output "$PWD/validation" > validation.log 2>&1
date -Is > "$work/workflow-finished.txt"

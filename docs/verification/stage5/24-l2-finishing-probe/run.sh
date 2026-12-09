#!/usr/bin/env bash
set -euo pipefail

phase=${1:?Use pilot or screen}
[[ "$phase" == pilot || "$phase" == screen ]]
work=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project="$work/project"
python=/home/ma-user/anaconda3/envs/MindSpore/bin/python
backend=matmul_chunked

exec 9>"$work/run.lock"
flock -n 9
trap 'code=$?; date -Is >> "$work/$phase.finished"; npu-smi info > "$work/$phase-after-npu.log" 2>&1 || true; printf "%s\n" "$code" > "$work/$phase.exit"' EXIT
printf 'running\n' > "$work/$phase.exit"
date -Is >> "$work/$phase.started"
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export PYTHONPATH="$project:$project/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$project"
mkdir -p "$work/l1" "$work/mse"

record() {
    printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$work/events.log"
}

preserve_partial() {
    local output=$1
    if [[ -e "$output" ]]; then
        mv -- "$output" "$output.partial-$(date +%s%N)"
    fi
}

train() {
    local group=$1 step=$2 output="$work/$1/step$2"
    if [[ -s "$output/report.json" ]]; then
        return
    fi
    preserve_partial "$output"
    local resume=()
    if [[ "$step" == 500 ]]; then
        resume=(--resume "$work/$group/step8/step_000008.ckpt")
    fi
    record "train $group $step"
    "$python" -u -m tools.experiment train --plan "configs/stage5_24_rgb_$group.json" \
        --dataset "$work/div2k" --until-step "$step" "${resume[@]}" --output "$output" \
        >> "$output.log" 2>&1
}

evaluate() {
    local output=$1
    shift
    if [[ -s "$output/per_image.csv" ]] &&
        "$python" -S -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["complete"])' "$output/report.json"; then
        return
    fi
    preserve_partial "$output"
    record "evaluate ${output#"$work/"}"
    "$python" -u -m tools.experiment evaluate --plan configs/stage5_24_rgb_l1.json \
        --dataset "$work/div2k" --split div2k-valid --conv-backend "$backend" --self-ensemble single \
        --output "$output" "$@" >> "$output.log" 2>&1
}

if [[ "$phase" == pilot ]]; then
    npu-smi info > "$work/before-npu.log"
    sha256sum "$work/div2k/manifest.json" weights/drct_l_x4_params_ema.ckpt configs/stage5_24_rgb_*.json > "$work/input-sha256.txt"
    train l1 8
    train mse 8
    "$python" -S -m tools.audit_l2_probe "$work" --pilot
    evaluate "$work/official"
else
    [[ $(cat "$work/pilot.exit") == 0 ]]
    train l1 500
    train mse 500
    for group in l1 mse; do
        prefix="$work/$group/step500"
        evaluate "$prefix-ema" --checkpoint "$prefix/ema.ckpt"
        evaluate "$prefix-live" --checkpoint "$prefix/ema.ckpt" --training-state "$prefix/step_000500.ckpt"
    done
    "$python" -S -m tools.audit_l2_probe "$work"
fi
record "$phase complete"

#!/usr/bin/env bash
set -euo pipefail

work=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project="$work/drct_ms"
dataset="$work/div2k"
backend=matmul_chunked
python=/home/ma-user/anaconda3/envs/MindSpore/bin/python

exec 9>"$work/run.lock"
flock -n 9
old_pythonpath="${PYTHONPATH:-}"
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export PYTHONPATH="$project:$project/src:$old_pythonpath"
cd "$project"
[[ "$(cat "$work/data.exit")" == 0 ]]
sha256sum "$dataset/manifest.json" configs/stage5_21_lr_*.json weights/drct_l_x4_params_ema.ckpt > "$work/input-sha256.txt"

trap 'code=$?; date -Is > "$work/finished.txt"; npu-smi info > "$work/after-npu.log" 2>&1 || true; printf "%s\n" "$code" > "$work/workflow.exit"' EXIT
printf 'running\n' > "$work/workflow.exit"
npu-smi info > "$work/before-npu.log"
date -Is >> "$work/started.txt"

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
    local extra=()
    if [[ "$step" == 1000 ]]; then
        extra=(--resume "$work/$group/step256/step_000256.ckpt")
    fi
    record "train $group $step"
    "$python" -u -m tools.experiment train --plan "configs/stage5_21_lr_$group.json" \
        --dataset "$dataset" --until-step "$step" "${extra[@]}" --output "$output" \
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
    "$python" -u -m tools.experiment evaluate --plan configs/stage5_21_lr_control.json \
        --dataset "$dataset" --split div2k-valid --conv-backend "$backend" --self-ensemble single \
        --output "$output" "$@" >> "$output.log" 2>&1
}

mkdir -p "$work/control" "$work/lower"
for step in 256 1000; do
    for group in control lower; do
        train "$group" "$step"
    done
done

evaluate "$work/official"
for step in 256 1000; do
    for group in control lower; do
        prefix="$work/$group/step$step"
        printf -v checkpoint 'step_%06d.ckpt' "$step"
        evaluate "$prefix-ema" --checkpoint "$prefix/ema.ckpt"
        evaluate "$prefix-live" --checkpoint "$prefix/ema.ckpt" --training-state "$prefix/$checkpoint"
    done
done
"$python" -S -m tools.audit_learning_rate --run "$work"
record "audit complete"

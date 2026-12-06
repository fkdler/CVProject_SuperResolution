#!/usr/bin/env bash
set -euo pipefail
work=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project="$work/project"
python=/home/ma-user/anaconda3/envs/MindSpore/bin/python
phase=${1:?Choose parity, pilot, or formal}
case "$phase" in parity|pilot|formal) ;; *) exit 2 ;; esac
out="$work/$phase"
mkdir -p "$out"
exec 9>"$work/run.lock"
flock -n 9
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export PYTHONPATH="$project:$project/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$project"
trap 'code=$?; date -Is > "$out/finished.txt"; npu-smi info > "$out/after-npu.log" 2>&1 || true; echo "$code" > "$out/workflow.exit"' EXIT
echo running > "$out/workflow.exit"
date -Is >> "$out/started.txt"

record() { echo "$(date -Is) $*" | tee -a "$out/events.log"; }
groups=(baseline channel spatial)
small="$project/data/DIV2K_baseline"
if [[ "$phase" == parity ]]; then
    for group in "${groups[@]}"; do
        mode=$group
        if [[ "$group" == baseline ]]; then mode=none; fi
        record "verify $group"
        "$python" -u -m tools.verify_rdg_local_mix --mode "$mode" --dataset "$small" \
            --output "$out/$group.json" > "$out/$group.log" 2>&1
    done
    "$python" -S -m tools.audit_rdg_local_mix parity "$out"
    exit
fi

test "$(cat "$work/parity/workflow.exit")" = 0
if [[ "$phase" == pilot ]]; then
    dataset=$small
    steps=2
else
    dataset="$work/div2k"
    steps=256
    test "$(cat "$work/pilot/workflow.exit")" = 0
    [[ "$(sha256sum "$dataset/manifest.json" | cut -d ' ' -f 1)" == d1992c960188f3ee0f9d6552438d1b8a51b9be6b26c22047c96cdee5f9c04642 ]]
fi

train() {
    local group=$1 plan=$2 output="$out/$1/train"
    if [[ -s "$output/report.json" ]]; then return; fi
    if [[ -e "$output" ]]; then mv -- "$output" "$output.partial-$(date +%s%N)"; fi
    record "train $group $steps"
    "$python" -u -m tools.experiment train --plan "$plan" --dataset "$dataset" --until-step "$steps" \
        --output "$output" >> "$output.log" 2>&1
}

evaluate() {
    local plan=$1 output=$2
    shift 2
    if [[ -s "$output/per_image.csv" ]] &&
        "$python" -S -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["complete"])' "$output/report.json"; then return; fi
    if [[ -e "$output" ]]; then mv -- "$output" "$output.partial-$(date +%s%N)"; fi
    record "evaluate ${output#"$out/"}"
    "$python" -u -m tools.experiment evaluate --plan "$plan" --dataset "$dataset" --conv-backend matmul_chunked \
        --self-ensemble single --output "$output" "$@" >> "$output.log" 2>&1
}

for group in "${groups[@]}"; do
    plan="configs/stage5_22_rdg_$group.json"
    mkdir -p "$out/$group"
    if [[ "$phase" == pilot ]]; then
        "$python" -S -c 'import json,sys; plan=json.load(open(sys.argv[1])); plan["dataset_selection"]="configs/div2k_baseline_selection.json"; print(json.dumps(plan))' \
            "$plan" > "$out/$group/plan.json"
        plan="$out/$group/plan.json"
    fi
    train "$group" "$plan"
done
if [[ "$phase" == formal ]]; then
    evaluate configs/stage5_22_rdg_baseline.json "$out/official"
    for group in "${groups[@]}"; do
        plan="configs/stage5_22_rdg_$group.json"
        root="$out/$group"
        ema="$root/train/ema.ckpt"
        extra=()
        if [[ "$group" != baseline ]]; then extra=(--measure-rdg-mix); fi
        evaluate "$plan" "$root/ema" --checkpoint "$ema" "${extra[@]}"
        evaluate "$plan" "$root/live" --checkpoint "$ema" --training-state "$root/train/step_000256.ckpt" "${extra[@]}"
        if [[ "$group" != baseline ]]; then
            evaluate "$plan" "$root/disabled" --checkpoint "$ema" --disable-rdg-mix
        fi
    done
fi
"$python" -S -m tools.audit_rdg_local_mix "$phase" "$out"
record "audit passed $phase"

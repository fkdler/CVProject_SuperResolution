#!/usr/bin/env bash
set -euo pipefail

phase=$1
root=$2
project=$3
dataset=$4
checkpoint=$5
case "$phase" in pilot|formal) ;; *) exit 2 ;; esac
case "$root" in /home/ma-user/work/*) ;; *) exit 2 ;; esac
mkdir -p "$root"
exec 9>"$root/run.lock"
flock -n 9
trap 'code=$?; date -Is > "$root/$phase.finished"; echo "$code" > "$root/$phase.exit"' EXIT
echo running > "$root/$phase.exit"
date -Is > "$root/$phase.started"
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
python=/home/ma-user/anaconda3/envs/MindSpore/bin/python
export PYTHONPATH="$project:$project/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$project"
plan="$project/configs/stage5_23_fiper.json"
common=(--plan "$plan" --dataset "$dataset")
npu-smi info > "$root/$phase.npu.log"
"$python" -u -m tools.probe_cloud --run-check --output "$root/$phase.environment.json" > "$root/$phase.environment.log" 2>&1

fit() {
    local step=$1 name
    shift
    printf -v name 'step%04d' "$step"
    if [[ -s "$root/$name/report.json" ]]; then return; fi
    if [[ -e "$root/$name" ]]; then mv -- "$root/$name" "$root/$name.partial-$(date +%s%N)"; fi
    "$python" -u -m tools.study_fiper train "${common[@]}" --pretrained "$checkpoint" --holdout "$root/holdout" \
        --until-step "$step" --output "$root/$name" "$@" > "$root/$name.log" 2>&1
}

score() {
    local name=$1
    shift
    if [[ -s "$root/$name/per_image.csv" ]] &&
        "$python" -S -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["complete"])' "$root/$name/report.json"; then return; fi
    if [[ -e "$root/$name" ]]; then mv -- "$root/$name" "$root/$name.partial-$(date +%s%N)"; fi
    "$python" -u -m tools.experiment evaluate "${common[@]}" --checkpoint "$checkpoint" --conv-backend matmul_chunked \
        --self-ensemble single --output "$root/$name" "$@" > "$root/$name.log" 2>&1
}

if [[ "$phase" == pilot ]]; then
    if [[ ! -s "$root/parity/report.json" ]]; then
        if [[ -e "$root/parity" ]]; then mv -- "$root/parity" "$root/parity.partial-$(date +%s%N)"; fi
        "$python" -u -m tools.study_fiper verify "${common[@]}" --pretrained "$checkpoint" \
            --output "$root/parity" > "$root/parity.log" 2>&1
    fi
    "$python" -u -m tools.study_fiper freeze-holdout --plan "$plan" --output "$root/holdout" > "$root/holdout.log" 2>&1
    fit 32
else
    test "$(cat "$root/pilot.exit")" = 0
    fit 256 --resume "$root/step0032"
    fit 1000 --resume "$root/step0256"
    score official
    for variant in concat factorized; do
        for kind in live ema; do
            name="$variant"_"$kind"
            score "$name" --feature-adapter "$root/step1000/$name.ckpt" --measure-feature-residual
        done
    done
fi
"$python" -S -m tools.audit_fiper "$root" "$phase" --plan "$plan" | tee "$root/$phase.audit.log"

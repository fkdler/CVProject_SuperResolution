#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 7 ]]; then
    echo "usage: $0 PROJECT OUTPUT MS_PYTHON REFERENCE_PYTHON DIV2K OFFICIAL_EMA HOLDOUT_MANIFEST" >&2
    exit 2
fi
project=$(realpath "$1")
out=$(realpath -m "$2")
python="$(realpath -- "$(dirname -- "$3")")/$(basename -- "$3")"
reference="$(realpath -- "$(dirname -- "$4")")/$(basename -- "$4")"
dataset=$(realpath "$5")
checkpoint=$(realpath "$6")
holdout=$(realpath "$7")
case "$project:$out" in /home/ma-user/work/*:/home/ma-user/work/*) ;; *) exit 2 ;; esac
[[ -x "$python" && -x "$reference" ]] || { echo "Both Python entries must be executable" >&2; exit 2; }
[[ "$python" != "$reference" ]] || { echo "Use separate MindSpore and PyTorch environments" >&2; exit 2; }
cd "$project"
exec 9>"$project/.fiper_direct.lock"
flock -n 9
mkdir "$out"
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export PYTHONPATH="$project:$project/src${PYTHONPATH:+:$PYTHONPATH}"
holdout_args=(--dataset "$dataset" --pretrained "$checkpoint" --holdout-manifest "$holdout"
              --parity-report "$out/parity/parity.json")
main_pid=$$
(
    while kill -0 "$main_pid" 2>/dev/null; do
        date -Is
        npu-smi info || true
        sleep 2
    done
) > "$out/npu-smi-samples.log" 2>&1 &
monitor=$!
finish() {
    local status=$?
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
    date -Is > "$out/finished.txt"
    echo "$status" > "$out/workflow.exit"
}
trap finish EXIT
date -Is > "$out/started.txt"
echo running > "$out/workflow.exit"

"$python" -u -m tools.probe_cloud --run-check --output "$out/environment.json" > "$out/environment.log" 2>&1
"$python" -u -m tools.verify_fiper_direct export --pretrained "$checkpoint" --output "$out/parity" > "$out/export.log" 2>&1
"$reference" -u -m tools.verify_fiper_direct reference --run "$out/parity" > "$out/reference.log" 2>&1
"$python" -u -m tools.verify_fiper_direct compare --run "$out/parity" > "$out/compare.log" 2>&1
for variant in official concat factorized; do
    "$python" -u -m tools.study_fiper_direct profile "${holdout_args[@]}" --variant "$variant" \
        --output "$out/$variant" > "$out/$variant.log" 2>&1
done

"$python" -u -m tools.study_fiper_direct pilot "${holdout_args[@]}" --until-step 2 \
    --output "$out/step0002" > "$out/step0002.log" 2>&1
"$python" -u -m tools.study_fiper_direct pilot "${holdout_args[@]}" --resume "$out/step0002" \
    --output "$out/step0032" > "$out/step0032.log" 2>&1
"$python" -u -m tools.study_fiper_direct audit --run "$out" > "$out/audit.log" 2>&1

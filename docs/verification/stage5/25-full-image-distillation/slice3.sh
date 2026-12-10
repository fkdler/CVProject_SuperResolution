#!/usr/bin/env bash
set -euo pipefail

part=${1:?Use train128, train256 or evaluate}
[[ "$part" == train128 || "$part" == train256 || "$part" == evaluate ]]
run=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
previous=/home/ma-user/work/stage5-l2-probe-r01
project="$previous/project"
python=/home/ma-user/anaconda3/envs/MindSpore/bin/python

exec 9>"$run/slice3.lock"
flock -n 9
trap 'code=$?; date -Is >> "$run/$part.finished"; npu-smi info > "$run/$part-npu-after.log" 2>&1 || true; printf "%s\n" "$code" > "$run/$part.exit"' EXIT
printf 'running\n' > "$run/$part.exit"
date -Is >> "$run/$part.started"
test "$(cat "$run/slice2.exit")" = 0
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
cd "$project"
export PYTHONPATH="$project:$project/src${PYTHONPATH:+:$PYTHONPATH}"
sha256sum -c "$previous/input-sha256.txt"
sha256sum -c "$run/source-sha256.txt"

record() {
    printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$run/slice3-events.log"
}

if [[ "$part" == evaluate ]]; then
    test "$(cat "$run/train256.exit")" = 0
    record "evaluate 256"
    "$python" -u -m tools.evaluate_full_image_distillation_probe --run "$run" \
        --dataset "$previous/div2k" --history "$previous/official/report.json" 2>&1 | tee -a "$run/slice3-evaluate.log"
else
    step=${part#train}
    if [[ "$step" == 256 ]]; then
        test "$(cat "$run/train128.exit")" = 0
    fi
    for arm in teacher mixed; do
        record "train $arm $step"
        "$python" -u -m tools.train_full_image_distillation_probe --run "$run" --dataset "$previous/div2k" \
            --arm "$arm" --until "$step" 2>&1 | tee -a "$run/slice3-$arm-$step.log"
    done
fi
record "$part complete"

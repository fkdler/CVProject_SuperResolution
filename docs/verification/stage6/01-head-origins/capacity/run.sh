#!/usr/bin/env bash
set -eo pipefail
cd /home/ma-user/work/stage6_01_20261130
. /usr/local/Ascend/cann-8.5.2/set_env.sh && export PATH=/home/ma-user/anaconda3/envs/MindSpore/bin:$PATH && export PYTHONPATH=$PWD/src:$PWD:$PYTHONPATH
export TIMEFORMAT='%3R'
out=$PWD/capacity
baseline=configs/experiment_baseline.json
candidate=configs/stage6_01_head_origins.json
run() {
    local name=$1
    shift
    echo "Starting $name at $(date -Is)"
    { time python -m tools.experiment "$@" --output "$out/$name" >"$out/$name.log" 2>&1; } 2>"$out/$name.wall"
    echo "Completed $name at $(date -Is)"
}
run b32 train --plan "$baseline" --until-step 32
run c32 train --plan "$candidate" --until-step 32
run b64 train --plan "$baseline" --resume "$out/b32/step_000032.ckpt"
run c64 train --plan "$candidate" --resume "$out/c32/step_000032.ckpt"
run a_eval evaluate --plan "$baseline"
run b32_eval evaluate --plan "$baseline" --checkpoint "$out/b32/ema.ckpt"
run c32_eval evaluate --plan "$candidate" --checkpoint "$out/c32/ema.ckpt"
run b64_eval evaluate --plan "$baseline" --checkpoint "$out/b64/ema.ckpt"
run c64_eval evaluate --plan "$candidate" --checkpoint "$out/c64/ema.ckpt"
for side in b c; do
    plan=$baseline
    if [[ $side == c ]]; then plan=$candidate; fi
    for size in 64 256; do
        run "${side}_bench_${size}" benchmark --plan "$plan" --shape "$size" "$size" --checkpoint "$out/${side}64/ema.ckpt"
    done
done

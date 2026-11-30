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
    { time python -m tools.experiment "$@" --conv-backend matmul_chunked --output "$out/$name" >"$out/$name.log" 2>&1; } 2>"$out/$name.wall"
    echo "Completed $name at $(date -Is)"
}
run c32_eval_chunked evaluate --plan "$candidate" --checkpoint "$out/c32/ema.ckpt"
run a_eval_chunked evaluate --plan "$baseline"
run b32_eval_chunked evaluate --plan "$baseline" --checkpoint "$out/b32/ema.ckpt"
run b64_eval_chunked evaluate --plan "$baseline" --checkpoint "$out/b64/ema.ckpt"
run c64_eval_chunked evaluate --plan "$candidate" --checkpoint "$out/c64/ema.ckpt"
for side in b c; do
    plan=$baseline
    if [[ $side == c ]]; then plan=$candidate; fi
    for size in 64 256; do
        run "${side}_bench_${size}" benchmark --plan "$plan" --shape "$size" "$size" --checkpoint "$out/${side}64/ema.ckpt"
    done
done

#!/usr/bin/env bash
set -eo pipefail
root=$(realpath "$1")
case "$root" in /home/ma-user/work/*) ;; *) exit 2 ;; esac
inputs="$root/inputs"
project="$inputs/drct_ms"
results="$root/sweep"
python=/home/ma-user/anaconda3/envs/MindSpore/bin/python
cd "$project"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH="$project:$project/src:$PYTHONPATH"
mkdir "$results"
exec 9>"$root/.benchmark.lock"
flock -n 9
date -Is > "$results/started.txt"
trap 'code=$?; date -Is > "$results/finished.txt"; echo "$code" > "$results/workflow.exit"; npu-smi info > "$results/after-npu.txt"' EXIT
npu-smi info > "$results/before-npu.txt"
sha256sum "$inputs"/stage-a-1500/step1500/* > "$results/stage-a-state-before.sha256"
echo running > "$results/workflow.exit"
base=(--resume "$inputs/stage-a-1500/step1500" --dataset "$inputs/div2k"
      --holdout-manifest "$inputs/holdout/manifest.json" --parity-report "$inputs/run01/parity/parity.json")
for batch in 1 2 4 8 16 32; do
    echo "$(date -Is) starting batch $batch"
    if ! timeout 360 "$python" -u -m tools.benchmark_fiper_training "${base[@]}" --batch "$batch" --output "$results/batch-$batch" \
            > "$results/batch-$batch.log" 2>&1; then
        echo "batch $batch failed, inspect batch-$batch.log" > "$results/sweep-stop.txt"
        exit 1
    fi
    decision=$("$python" - "$results" "$batch" <<'PY'
import json
from pathlib import Path
import sys

root, batch = Path(sys.argv[1]), int(sys.argv[2])
def read(size):
    return json.loads((root / f"batch-{size}/result.json").read_text())

current = read(batch)
if batch == 32:
    print("reached batch 32")
elif current["peak_reserved_bytes"] > 24 * 1024**3:
    print("measured reserved pool exceeded 24 GiB")
elif batch >= 4:
    previous = read(batch // 2)
    reserve = current["peak_reserved_bytes"]
    predicted = reserve + 2 * max(0, reserve - previous["peak_reserved_bytes"])
    rate = current["patches_per_second"]
    if predicted > 24 * 1024**3:
        print(f"next reserved-pool projection {predicted / 1024**3:.2f} GiB exceeds 24 GiB")
    elif rate < 1.05 * previous["patches_per_second"] and (
        previous["patches_per_second"] < 1.05 * read(batch // 4)["patches_per_second"]
    ):
        print("two consecutive throughput gains under 5%")
PY
)
    if [[ -n "$decision" ]]; then
        echo "$decision" > "$results/sweep-stop.txt"
        break
    fi
done
if [[ -f "$results/batch-4/result.json" ]]; then
    for mode in prefetch device-resident; do
        echo "$(date -Is) starting batch 4 $mode comparison"
        status=0
        timeout 360 "$python" -u -m tools.benchmark_fiper_training "${base[@]}" --batch 4 "--$mode" \
            --output "$results/$mode-batch-4" > "$results/$mode-batch-4.log" 2>&1 || status=$?
        echo "$status" > "$results/$mode-batch-4.exit"
    done
fi
sha256sum -c "$results/stage-a-state-before.sha256" > "$results/stage-a-state-after.txt"

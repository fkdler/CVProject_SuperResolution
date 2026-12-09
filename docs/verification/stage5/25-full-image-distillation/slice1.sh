#!/usr/bin/env bash
set -euo pipefail

run=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
previous=/home/ma-user/work/stage5-l2-probe-r01
project="$previous/project"
python=/home/ma-user/anaconda3/envs/MindSpore/bin/python
exec 9>"$run/slice1.lock"
flock -n 9
trap 'code=$?; date -Is > "$run/finished.txt"; npu-smi info > "$run/npu-after.log" 2>&1 || true; printf "%s\n" "$code" > "$run/slice1.exit"' EXIT
printf 'running\n' > "$run/slice1.exit"
date -Is > "$run/started.txt"
npu-smi info > "$run/npu-before.log"
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
cd "$project"
export PYTHONPATH="$project:$project/src${PYTHONPATH:+:$PYTHONPATH}"
sha256sum -c "$previous/input-sha256.txt"
sha256sum tools/study_full_image_distillation.py "$run/slice1.sh" > "$run/source-sha256.txt"

study() {
    local log=$1
    shift
    date -Is
    "$python" -u -m tools.study_full_image_distillation "$@" \
        --run "$run" --dataset "$previous/div2k" --count 24 2>&1 | tee -a "$run/$log.log"
}

study teacher teacher
study batch2-step4 train --batch 2 --until 4
study batch2-step8 train --batch 2 --resume 4 --until 8
batch4=skipped_by_memory_estimate
if "$python" -S -c 'import json,sys; peaks=[json.load(open(p))["peak_allocated_bytes"] for p in sys.argv[1:]]; sys.exit(0 if 2*max(peaks)+8*2**30 <= 64*2**30 else 1)' \
    "$run/batch2/step004/report.json" "$run/batch2/step008/report.json"; then
    if study batch4-step3 train --batch 4 --until 3; then
        batch4=passed
    elif grep -Eiq 'out of memory|memory allocation failed|allocate memory failed|alloc device memory' "$run/batch4-step3.log"; then
        batch4=allocation_failed
    else
        exit 1
    fi
fi

"$python" -S - "$run" "$batch4" <<'PY'
import collections
import datetime
import json
import statistics
import sys
from pathlib import Path

path = Path(sys.argv[1])
teachers = json.loads((path / "teachers-024.json").read_text())
rows = teachers["records"]
assert len(rows) == len({row["id"] for row in rows}) == 24
assert all(len(row["view_seconds"]) == 4 and row["id"] < "0801" for row in rows)
assert collections.Counter(row["stratum"] for row in rows) == {1: 6, 2: 6, 3: 6, 4: 6}
teacher_wall = teachers["invocation_seconds"]
# The first row includes the cold view boot. Subsequent rows provide the per-stratum projection.
means = [statistics.mean(row["seconds"] for row in rows[1:] if row["stratum"] == i) for i in range(1, 5)]
projection = {str(n): n/4 * sum(means) for n in (176, 200, 800)}
result = {"teachers": {"count": 24, "forward_count": 96, "bytes": teachers["bytes"],
                        "invocation_seconds": teacher_wall, "file_dtypes": dict(collections.Counter(row["dtype"] for row in rows)),
                        "worst_fp16_rmse": max(row["fp16_rgb_rmse"] for row in rows),
                        "worst_fp16_psnr_abs_delta": max(abs(row["fp16_psnr_delta"]) for row in rows),
                        "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in rows),
                        "warm_image_mean_seconds_by_area_quartile": means,
                        "projected_warm_seconds": projection, "ids": [row["id"] for row in rows]},
          "batch4": sys.argv[2], "capacity": {},
          "elapsed_seconds": (datetime.datetime.now(datetime.timezone.utc) -
                              datetime.datetime.fromisoformat((path / "started.txt").read_text().strip())).total_seconds()}
for batch, target in [(2, 4), (2, 8)] + ([(4, 3)] if sys.argv[2] == "passed" else []):
    label = f"batch{batch}/step{target:03d}"
    report = json.loads((path / label / "report.json").read_text())
    assert report["checkpoint"]["state_tensors"] == 3667
    assert report["checkpoint"]["completed_steps"] == target
    assert all(row["all_gradients_finite"] and row["gradient_tensors"] == 916 for row in report["rows"])
    result["capacity"][label] = {key: report[key] for key in
                                 ("steady_step_seconds", "peak_allocated_bytes", "peak_reserved_bytes", "wall_seconds", "resume")}
assert result["capacity"]["batch2/step008"]["resume"]["state_tensors_exactly_restored"] == 3667
temporary = path / "slice1-summary.json.part"
temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
temporary.replace(path / "slice1-summary.json")
PY

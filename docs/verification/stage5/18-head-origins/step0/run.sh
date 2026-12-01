#!/usr/bin/env bash
set -euo pipefail
formal=/home/ma-user/work/stage6_01_formal_20261130
project="$formal/drct_ms"
out=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$out"
trap 'npu-smi info > after-npu.log 2>&1 || true' EXIT
date -Is > started.txt
npu-smi info > before-npu.log
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONPATH="$project:$project/src${PYTHONPATH:+:$PYTHONPATH}"
{
    uname -m
    printf 'conda_env=%s\n' "${CONDA_DEFAULT_ENV:-}"
    command -v python
    python -V
    python -c 'from pathlib import Path; from tools.cloud_guard import require_cloud_workspace; import platform, sys; require_cloud_workspace(); import mindspore; print("MindSpore", mindspore.__version__); assert platform.machine() == "aarch64" and sys.version_info[:2] == (3, 11) and mindspore.__version__ == "2.7.2"'
    npu-smi info -l
    test -f /usr/local/Ascend/cann-8.5.2/set_env.sh
    printf 'ascend_toolkit=%s\n' "${ASCEND_TOOLKIT_HOME:-}"
} > environment.txt 2>&1
sha256sum "$project/configs"/stage6_01_formal_{baseline,candidate}.json > plan-sha256.txt
official="$project/weights/drct_l_x4_params_ema.ckpt"

for group in baseline candidate; do
    mkdir "$group"
    (
        cd "$group"
        python -u -m tools.experiment evaluate \
            --plan "$project/configs/stage6_01_formal_$group.json" \
            --dataset "$formal/div2k" --checkpoint "$official" \
            --conv-backend matmul_chunked --self-ensemble single --output "$PWD/validation"
    ) > "$group/validation.log" 2>&1
done

python -S audit.py "$out" "$formal" > audit.log 2>&1
date -Is > finished.txt

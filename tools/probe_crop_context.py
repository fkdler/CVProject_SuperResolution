"""Compare real and reflected LR context around the same DIV2K crop."""

import argparse
import json
from pathlib import Path
import statistics

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import (
    OFFICIAL, PLAN, create_output, environment, evaluation_inputs, load_model,
    read_json, source_hashes, write_json,
)


def probe(output):
    import numpy as np
    from drct_ms.evaluation import file_sha256, input_from_bgr, metrics, to_bgr_uint8

    plan = read_json(PLAN)
    config = plan["training"]
    backend = "matmul_chunked"
    pairs, dataset_sha, read_pair = evaluation_inputs("div2k-valid", None, plan)
    reference = read_json(ROOT / "docs/verification/experiment_baseline/acceptance.json")
    if dataset_sha != reference["dataset_manifest_sha256"] or len(pairs) != 8:
        raise ValueError("Expected the fixed eight DIV2K validation images")
    ms, model, checkpoint = load_model(OFFICIAL, config["mode"], config["seed"], backend)
    margin = model.window_size
    core = config["lr_patch_size"]
    extent = core + 2 * margin
    scale = model.upscale
    offset = margin * scale
    rows = []
    create_output(output)
    for pair in pairs:
        image, target, _ = read_pair(pair["id"])
        height, width = image.shape[:2]
        if min(height, width) < extent:
            raise ValueError(f"Image too small for paired crop: {pair['id']}")
        for y, x in ((1, 1), (1, 3), (3, 1), (3, 3)):
            top, left = (height - extent) * y // 4, (width - extent) * x // 4
            real = image[top:top + extent, left:left + extent]
            center = real[margin:-margin, margin:-margin]
            padding = ((margin, margin), (margin, margin), (0, 0))
            truth = target[scale * (top + margin):scale * (top + margin + core),
                           scale * (left + margin):scale * (left + margin + core)]
            scores = {}
            for name, patch in (("core_only", center), ("reflect", np.pad(center, padding, mode="reflect")),
                                ("real", real)):
                sr = model(ms.Tensor(input_from_bgr(patch), ms.float32))
                if name != "core_only":
                    sr = sr[:, :, offset:-offset, offset:-offset]
                predicted = to_bgr_uint8(sr.asnumpy())
                scores[name] = {"y_shave4": metrics(predicted, truth),
                                "y_shave32": metrics(predicted[28:-28, 28:-28], truth[28:-28, 28:-28])}
            rows.append({"id": pair["id"], "top_left_lr96": [top, left], "lr_sha256": pair["lr"]["sha256"],
                         "hr_sha256": pair["hr"]["sha256"], "scores": scores})
        print(f"{pair['id']}: {len(rows)}/32", flush=True)
    summary = {}
    for protocol in ("y_shave4", "y_shave32"):
        averages = {name: {key: statistics.mean(row["scores"][name][protocol][key] for row in rows)
                           for key in ("psnr", "ssim")} for name in rows[0]["scores"]}
        deltas = [row["scores"]["real"][protocol]["psnr"] - row["scores"]["reflect"][protocol]["psnr"] for row in rows]
        summary[protocol] = {"averages": averages, "real_vs_reflect_psnr_delta": statistics.mean(deltas),
                             "real_better_patches": sum(delta > 0 for delta in deltas)}
    report = {"checkpoint_sha256": checkpoint["checkpoint_sha256"], "dataset_manifest_sha256": dataset_sha,
              "source_sha256": {**source_hashes(), "tools/probe_crop_context.py": file_sha256(__file__)},
              "environment": environment(ms, config["mode"], backend), "core_lr": core, "margin_lr": margin,
              "views": "identity", "summary": summary, "rows": rows}
    write_json(output / "report.json", report)
    print(json.dumps(summary, indent=2))


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    probe(parser.parse_args().output)


if __name__ == "__main__":
    main()

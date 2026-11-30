"""Audit the two untrained structures against the archived formal pair on ModelArts."""

import csv
import json
from pathlib import Path
import sys

from tools.cloud_guard import require_cloud_workspace


IDENTITY = ("split", "scope", "protocol", "quantization", "padding", "dataset_manifest_sha256",
            "source_sha256", "evaluation_order", "self_ensemble", "environment")
IMAGE_IDENTITY = ("lr_shape", "bottom_hr", "right_hr", "lr_sha256", "hr_sha256")
METRICS = ("psnr", "ssim")


def report(root, group, head_origins, kind):
    path = root / group / "validation/report.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    checkpoint = result["checkpoint"]
    if (not result["complete"] or result["split"] != "div2k-valid"
            or result["scope"] != "full-image" or result["self_ensemble"]["mode"] != "single"
            or len(result["rows"]) != 8 or len({row["id"] for row in result["rows"]}) != 8
            or checkpoint["kind"] != kind or checkpoint["branch"] != "params_ema"
            or checkpoint["config"].get("head_origins", "official") != head_origins):
        raise ValueError(f"Unexpected report contents: {path}")
    return result


def main():
    require_cloud_workspace()
    output, formal = map(Path, sys.argv[1:])
    baseline = report(output, "baseline", "official", "official_conversion")
    candidate = report(output, "candidate", "half_shift", "official_conversion")
    old_baseline = report(formal, "official", "official", "official_conversion")
    trained = report(formal, "candidate", "half_shift", "experiment_ema")
    for compared in (candidate, old_baseline, trained):
        for field in IDENTITY:
            if baseline[field] != compared[field]:
                raise ValueError(f"Evaluation identity mismatch: {field}")

    def network(item):
        return {key: value for key, value in item["checkpoint"]["config"].items() if key != "head_origins"}

    if any(network(item) != network(baseline) for item in (candidate, old_baseline, trained)):
        raise ValueError("Network configuration differs beyond the attention-head origins")
    if any(baseline["checkpoint"]["checkpoint_sha256"] != item["checkpoint"]["checkpoint_sha256"]
           for item in (candidate, old_baseline)):
        raise ValueError("Step 0 images must use the same official EMA")
    if trained["checkpoint"]["step"] != 1000:
        raise ValueError("Expected the formal candidate at step 1000")
    if trained["checkpoint"]["source_checkpoint_sha256"] != baseline["checkpoint"]["source_checkpoint_sha256"]:
        raise ValueError("Trained candidate and official EMA come from different source checkpoints")

    comparisons = []
    for base, shifted, old, later in zip(baseline["rows"], candidate["rows"], old_baseline["rows"],
                                         trained["rows"], strict=True):
        if any(any(other[key] != base[key] for key in ("id", *IMAGE_IDENTITY))
               for other in (shifted, old, later)):
            raise ValueError(f"Image identity mismatch: {base['id']}")
        row = {"id": base["id"]}
        for metric in METRICS:
            row[f"official_{metric}"] = base[metric]
            row[f"shifted_step0_{metric}"] = shifted[metric]
            row[f"step0_delta_{metric}"] = shifted[metric] - base[metric]
            row[f"shifted_step1000_{metric}"] = later[metric]
            row[f"step1000_minus_step0_{metric}"] = later[metric] - shifted[metric]
        comparisons.append(row)

    old_delta = {metric: max(abs(now[metric] - old[metric]) for now, old in
                             zip(baseline["rows"], old_baseline["rows"], strict=True)) for metric in METRICS}
    result = {
        "dataset_manifest_sha256": baseline["dataset_manifest_sha256"],
        "official_ema_sha256": baseline["checkpoint"]["checkpoint_sha256"],
        "step1000_ema_sha256": trained["checkpoint"]["checkpoint_sha256"],
        "official_repeat_max_per_image_abs_delta": old_delta,
        "average": {key: sum(row[key] for row in comparisons) / len(comparisons)
                    for key in comparisons[0] if key != "id"},
        "step0_psnr_higher_than_official": sum(row["step0_delta_psnr"] > 0 for row in comparisons),
        "step1000_psnr_higher_than_step0": sum(row["step1000_minus_step0_psnr"] > 0 for row in comparisons),
        "images": len(comparisons),
    }
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (output / "comparison.json").write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()

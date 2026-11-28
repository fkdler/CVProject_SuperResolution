"""Compare already-fitted D4 fusion weights on full Set14 images."""

import argparse
import csv
import json
from pathlib import Path
import statistics
import time

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import OFFICIAL, PLAN, create_output, environment, evaluation_inputs, load_model, read_json, source_hashes, write_json
from tools.probe_subpixel_fusion import BACKEND, native_phase, verify_phase_layout


def frozen_scales(ms, pilot, views):
    import numpy as np

    layout = np.array([[native_phase(row, col, view) for view in views]
                       for row in range(4) for col in range(4)])
    view_record = [{"transpose_hw": transpose, "flip_axes_nchw": list(axes)} for transpose, axes in views]
    if pilot["views"] != view_record or pilot["native_phase_layout"] != layout.tolist():
        raise ValueError("Pilot weights use a different order or phase geometry")
    verify_phase_layout(ms, views, layout)

    def convex_weights(values, size):
        weights = np.asarray(values, dtype=np.float64)
        if (weights.shape != (size,) or not np.isfinite(weights).all()
                or np.any(weights < 0) or not np.isclose(weights.sum(), 1.0, rtol=0, atol=1e-8)):
            raise ValueError("Expected finite nonnegative fusion weights with unit sum")
        return weights

    global_weights = convex_weights(pilot["weights"]["global"], len(views))
    groups = {tuple(entry["native_phases"]): convex_weights(entry["weights"], len(entry["native_phases"]))
              for entry in pilot["weights"]["phase_groups"]}
    orbits = [tuple(sorted(set(phases))) for phases in layout.tolist()]
    if set(groups) != set(orbits) or len(groups) != len(pilot["weights"]["phase_groups"]):
        raise ValueError("Pilot phase groups differ from the D4 orbits")
    coefficients = np.empty_like(layout, dtype=np.float64)
    for position, (phases, orbit) in enumerate(zip(layout, orbits, strict=True)):
        for phase, weight in zip(orbit, groups[orbit], strict=True):
            in_group = phases == phase
            coefficients[position, in_group] = weight / in_group.sum()
    np.testing.assert_allclose(coefficients.sum(axis=1), 1, rtol=0, atol=1e-8)
    phase_weights = [ms.Tensor(weights.reshape(1, 1, 1, 4, 1, 4), ms.float32) for weights in coefficients.T]
    return global_weights.tolist(), phase_weights


def evaluate(pilot_path, destination):
    from drct_ms.evaluation import PROTOCOLS, file_sha256, input_from_bgr, metrics, reflect_pad_to_window, to_bgr_uint8, unpad_output
    from drct_ms.self_ensemble import ENSEMBLE_VIEWS, oriented_forward

    pilot = read_json(pilot_path)
    plan = read_json(PLAN)
    pairs, data_hash, read_pair = evaluation_inputs("set14", None, plan)
    if data_hash != read_json(ROOT / "docs/verification/stage3/evaluation_parity.json")["dataset_manifest_sha256"]:
        raise ValueError("Expected the pinned Set14 manifest")
    ms, model, checkpoint = load_model(OFFICIAL, "pynative", plan["training"]["seed"], BACKEND)
    sources = source_hashes()
    if (pilot["checkpoint"] != checkpoint["checkpoint_sha256"] or pilot["sources"] != sources
            or pilot["dataset"] != read_json(ROOT / "docs/verification/experiment_baseline/acceptance.json")["dataset_manifest_sha256"]):
        raise ValueError("Pilot weights differ from the backbone, source or DIV2K dataset identity")
    views = ENSEMBLE_VIEWS["d4"]
    global_weights, phase_weights = frozen_scales(ms, pilot, views)
    output = create_output(destination)
    names = ("d4", "global", "phase")
    rows = []
    report = {
        "split": "set14", "scope": "full-image", "diagnostic_scope": "archived DIV2K weights",
        "protocol": PROTOCOLS["y_shave4"], "dataset_manifest_sha256": data_hash,
        "checkpoint_sha256": checkpoint["checkpoint_sha256"], "pilot_sha256": file_sha256(pilot_path),
        "weights": pilot["weights"], "source_sha256": {**sources, "tools/evaluate_subpixel_fusion.py": file_sha256(__file__)},
        "environment": environment(ms, "pynative", BACKEND),
        "timing_scope": "one shared eight-view pass, device fusion and FP32 output return",
        "rows": rows, "complete": False,
    }
    report_path = output / "report.json"
    write_json(report_path, report)
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    for pair in pairs:
        lr, hr, _ = read_pair(pair["id"])
        padded, size = reflect_pad_to_window(input_from_bgr(lr), checkpoint["config"]["window_size"])
        started = time.perf_counter()
        value = ms.Tensor(padded, ms.float32)
        sums = {}
        for view, global_weight, phase_weight in zip(views, global_weights, phase_weights, strict=True):
            prediction = oriented_forward(model, value, view)
            height, width = prediction.shape[-2:]
            phased = prediction.reshape(1, 3, height // 4, 4, width // 4, 4) * phase_weight
            for name, term in zip(names, (prediction, prediction * global_weight, phased.reshape(prediction.shape)), strict=True):
                sums[name] = sums[name] + term if name in sums else term
            ms.runtime.synchronize()
        sums["d4"] = sums["d4"] / len(views)
        quantized = {name: to_bgr_uint8(unpad_output(value.asnumpy(), size)) for name, value in sums.items()}
        elapsed = time.perf_counter() - started
        row = {"id": pair["id"], "lr_sha256": pair["lr"]["sha256"], "hr_sha256": pair["hr"]["sha256"],
               "shared_inference_seconds": elapsed,
               "scores": {name: metrics(image, hr) for name, image in quantized.items()}}
        rows.append(row)
        write_json(report_path, report)
        print(json.dumps(row, allow_nan=False), flush=True)
    for name in names:
        records = [{**{key: value for key, value in row.items() if key != "scores"}, **row["scores"][name]} for row in rows]
        with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    report["modes"] = {name: {key: statistics.mean(row["scores"][name][key] for row in rows)
                             for key in ("psnr", "ssim")} for name in names}
    report["allocator_peak_bytes_shared_run"] = ms.runtime.max_memory_allocated()
    report["complete"] = True
    write_json(report_path, report)


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.pilot, args.output)


if __name__ == "__main__":
    main()

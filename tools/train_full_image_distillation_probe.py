"""Train one of the paired LR96 four-rotation distillation arms on ModelArts."""

import argparse
import fcntl
import json
from pathlib import Path
import statistics
import time

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import OFFICIAL, WORK, batch_hash, environment, load_model, read_json, source_hashes, write_json
from tools.study_full_image_distillation import (HR_MARGIN, PATCH, SELECTION, cache_record,
                                                  div2k_dataset, selected_images, training_batch)

ARMS = ("teacher", "mixed")
STEPS = (128, 256)
MANIFEST_SHA256 = "121b7cffd0928b338e2f15357ff91054490be06fd90137ca3700e2f6e8a76f23"
CONFIG = {"mode": "pynative", "seed": 0, "lr_patch_size": PATCH, "batch_size": 2, "learning_rate": 5e-6,
          "milestones": [], "gamma": 0.5, "betas": [0.9, 0.99], "eps": 1e-8, "weight_decay": 0.0,
          "ema_decay": 0.99, "pixel_loss": "mse"}


def load_teachers(run, dataset):
    from drct_ms.evaluation import file_sha256

    path = run / "teachers-200.json"
    if file_sha256(path) != MANIFEST_SHA256:
        raise ValueError("The 200-image teacher manifest changed after the slice 2 audit")
    teacher = read_json(path)
    identity, records = teacher["identity"], teacher["records"]
    expected = selected_images(dataset)[:200]
    if (identity["dataset_manifest_sha256"] != dataset.manifest_sha256
            or identity["official_ema_sha256"] != file_sha256(OFFICIAL)
            or identity["rotations_degrees"] != [0, 90, 180, 270]
            or [(r["id"], r["stratum"], r["padded_lr_pixels"]) for r in records] != expected):
        raise ValueError("Teacher manifest provenance does not match the frozen probe split")
    directory = run / "teachers"
    for row in records:
        if cache_record(directory, row["id"], identity) != {**row, "identity": identity}:
            raise ValueError(f"Missing or mismatched cached teacher for {row['id']}")
    return directory, [row["id"] for row in records]


def train(args):
    import numpy as np
    from drct_ms.evaluation import file_sha256
    from drct_ms.models.drct import DropPath
    from drct_ms.training import Trainer

    command_started = time.perf_counter()
    dataset = div2k_dataset(args.dataset, SELECTION)
    cache, ids = load_teachers(args.run, dataset)
    identity = {"dataset_manifest_sha256": dataset.manifest_sha256, "teacher_manifest_sha256": MANIFEST_SHA256,
                "official_ema_sha256": file_sha256(OFFICIAL), "train_ids": ids, "arm": args.arm,
                "training": CONFIG, "drop_path_rate": 0.0,
                "source_sha256": {**source_hashes(), "probe": file_sha256(__file__),
                                  "paired_input": file_sha256(Path(__file__).with_name("study_full_image_distillation.py"))}}
    directory = args.run / "probe" / args.arm
    output = directory / f"step{args.until}"
    checkpoint = output / f"step_{args.until:06d}.ckpt"
    if (output / "report.json").is_file():
        report = read_json(output / "report.json")
        if report["identity"] != identity or report["checkpoint"]["checkpoint_sha256"] != file_sha256(checkpoint):
            raise ValueError(f"Completed segment has different identity or corrupted state: {output}")
        return
    if output.exists():
        output.rename(output.with_name(f"{output.name}.partial-{time.time_ns()}"))
    output.mkdir(parents=True)
    ms, model, info = load_model(OFFICIAL, CONFIG["mode"], CONFIG["seed"])
    if info["checkpoint_sha256"] != identity["official_ema_sha256"] or info["kind"] != "official_conversion":
        raise ValueError("Probe must start from the audited official EMA")
    for _, cell in model.cells_and_names():
        if isinstance(cell, DropPath):
            cell.drop_prob = 0.0
    parameters = model.trainable_params()
    if (len(parameters), sum(p.size for p in parameters)) != (916, 27_580_719):
        raise ValueError("The entire official DRCT-L model must be trainable")
    trainer = Trainer(model, CONFIG)
    if args.arm == "teacher":
        def loss(lr, targets):
            center = model(lr)[:, :, HR_MARGIN:-HR_MARGIN, HR_MARGIN:-HR_MARGIN]
            return ms.ops.mean(ms.ops.square(center - targets[:, :3]))
    else:
        def loss(lr, targets):
            center = model(lr)[:, :, HR_MARGIN:-HR_MARGIN, HR_MARGIN:-HR_MARGIN]
            teacher_mse = ms.ops.mean(ms.ops.square(center - targets[:, :3]))
            hr_mse = ms.ops.mean(ms.ops.square(center - targets[:, 3:]))
            return 0.5 * (teacher_mse + hr_mse)

    trainer.grad_fn = ms.value_and_grad(loss, grad_position=None, weights=trainer.optimizer.parameters)
    resume, expected_input = None, None
    if args.until == 256:
        previous = directory / "step128"
        resume = trainer.restore(previous / "step_000128.ckpt", identity)
        expected_input = read_json(previous / "report.json")["next_batch_sha256"]
    rows = []
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    with (output / "train.jsonl").open("w", encoding="utf-8") as stream:
        for step in range(trainer.step, args.until):
            before = time.perf_counter()
            lr, teacher, hr, samples = training_batch(dataset, cache, ids, step, CONFIG["batch_size"])
            digests = [batch_hash((lr, teacher)), batch_hash((lr, hr))]
            if not rows and expected_input is not None and digests != expected_input:
                raise ValueError("Restored LR/teacher/HR batch differs from the saved fingerprint")
            update = trainer.update(lr, np.concatenate((teacher, hr), axis=1))
            row = {**update, "batch_sha256": digests, "samples": samples, "wall_seconds": time.perf_counter() - before}
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            if step == 0 or step == 128 or (step + 1) % 16 == 0:
                print(f'{args.arm} step {step + 1}/{args.until} {row["wall_seconds"]:.3f}s', flush=True)
    saved = trainer.save(checkpoint, identity)
    lr, teacher, hr, _ = training_batch(dataset, cache, ids, trainer.step, CONFIG["batch_size"])
    write_json(output / "report.json", {"identity": identity, "environment": environment(ms, CONFIG["mode"]),
               "checkpoint": saved, "resume": resume, "next_batch_sha256": [batch_hash((lr, teacher)), batch_hash((lr, hr))],
               "steady_step_median_seconds": statistics.median(row["wall_seconds"] for row in rows[2:]),
               "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in rows),
               "command_wall_seconds": time.perf_counter() - command_started})


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--until", type=int, choices=STEPS, required=True)
    args = parser.parse_args()
    args.run = args.run.resolve()
    if not args.run.is_relative_to(WORK) or args.run == WORK:
        raise ValueError("Use a persistent work subdirectory")
    with (args.run / "command.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == "__main__":
    main()

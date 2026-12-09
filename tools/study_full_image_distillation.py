"""Generate resumable four-rotation teachers and test LR96 training on ModelArts."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import statistics
import time

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import (OFFICIAL, WORK, batch_hash, div2k_dataset, environment,
                              load_model, read_json, source_hashes, write_json)
from tools.fetch_set14 import png_header

SELECTION = {"dataset_selection": "configs/div2k_stage6_formal_selection.json"}
ROTATIONS = ((False, ()), (True, (2,)), (False, (2, 3)), (True, (3,)))
EVAL_BACKEND = "matmul_chunked"
WINDOW, PATCH, HR_MARGIN = 16, 96, 64


def selected_images(dataset):
    ranked = []
    for image_id in dataset.train_ids:
        shape = png_header(dataset.paths[image_id][0])
        area = ((shape["height"] + 15) // 16) * ((shape["width"] + 15) // 16) * 256
        ranked.append((area, image_id))
    ranked.sort()
    if len(ranked) != 800:
        raise ValueError("Expected the audited DIV2K train split")
    strata = [sorted(ranked[i:i + 200], key=lambda row: hashlib.sha256(
        f"stage5-25-v1/{row[1]}".encode("ascii")).digest()) for i in range(0, 800, 200)]
    return [(image_id, rank + 1, area) for selected in zip(*strata, strict=True)
            for rank, (area, image_id) in enumerate(selected)]


def cache_record(directory, image_id, identity):
    import numpy as np
    from drct_ms.evaluation import file_sha256

    path = directory / f"{image_id}.npy"
    sidecar = path.with_suffix(".json")
    if not path.is_file() or not sidecar.is_file():
        return None
    record = read_json(sidecar)
    if record["id"] != image_id or record["identity"] != identity or record["sha256"] != file_sha256(path):
        raise ValueError(f"Existing teacher identity or SHA-256 mismatch for {image_id}")
    value = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(value.shape) != record["shape"] or value.dtype.name != record["dtype"]:
        raise ValueError(f"Existing teacher shape/dtype mismatch for {image_id}")
    return record


def teacher(args, dataset, selected):
    import numpy as np
    from drct_ms.evaluation import (file_sha256, input_from_bgr, metrics, reflect_pad_to_window,
                                    to_bgr_uint8, unpad_output)
    from drct_ms.self_ensemble import oriented_forward

    started = time.perf_counter()
    cache = args.run / "teachers"
    cache.mkdir(exist_ok=True)
    identity = {"procedure": 1, "official_ema_sha256": file_sha256(OFFICIAL),
                "dataset_manifest_sha256": dataset.manifest_sha256, "rotations_degrees": [0, 90, 180, 270],
                "source_sha256": source_hashes(), "conv_backend": EVAL_BACKEND}
    records = []
    model = None
    pairs = {p["id"]: p for p in dataset.pairs if p["split"] == "train"}
    for image_id, stratum, area in selected[:args.count]:
        old = cache_record(cache, image_id, identity)
        if old is not None:
            records.append(old)
            continue
        if model is None:
            ms, model, info = load_model(OFFICIAL, "pynative", 0, EVAL_BACKEND)
            if info["checkpoint_sha256"] != identity["official_ema_sha256"] or info["kind"] != "official_conversion":
                raise ValueError("Expected the official EMA teacher")
        wall_start = time.perf_counter()
        lr, hr, _ = dataset.read_pair(image_id)
        padded, original = reflect_pad_to_window(input_from_bgr(lr), WINDOW)
        value = ms.Tensor(padded, ms.float32)
        ms.runtime.synchronize()
        ms.runtime.reset_peak_memory_stats()
        total, seconds = None, []
        for view in ROTATIONS:
            before = time.perf_counter()
            prediction = oriented_forward(model, value, view)
            ms.runtime.synchronize()
            seconds.append(time.perf_counter() - before)
            total = prediction if total is None else total + prediction
            ms.runtime.synchronize()
        fp32 = np.ascontiguousarray(unpad_output((total / 4).asnumpy(), original)[0])
        if fp32.shape != (3, *hr.shape[:2]) or fp32.dtype != np.float32 or not np.isfinite(fp32).all():
            raise ValueError(f"Invalid aligned teacher for {image_id}")
        fp16 = fp32.astype(np.float16)
        restored = fp16.astype(np.float32)
        if not np.isfinite(restored).all():
            raise ValueError(f"Nonfinite FP16 storage round-trip for {image_id}")
        rmse = float(np.sqrt(np.mean(np.square(restored - fp32), dtype=np.float64)))
        raw_scores = metrics(to_bgr_uint8(fp32[None]), hr)
        error_psnr = metrics(to_bgr_uint8(restored[None]), hr)["psnr"] - raw_scores["psnr"]
        stored = fp16 if rmse <= 2.5e-4 and abs(error_psnr) <= 0.005 else fp32
        path = cache / f"{image_id}.npy"
        temporary = path.with_suffix(".npy.part")
        write_start = time.perf_counter()
        with temporary.open("wb") as stream:
            np.save(stream, stored, allow_pickle=False)
        digest = file_sha256(temporary)
        temporary.replace(path)
        record = {"id": image_id, "stratum": stratum, "padded_lr_pixels": area,
                  "lr_sha256": pairs[image_id]["lr"]["sha256"], "identity": identity,
                  "dtype": stored.dtype.name, "shape": list(stored.shape), "bytes": path.stat().st_size,
                  "sha256": digest, "view_seconds": seconds, "seconds": time.perf_counter() - wall_start,
                  "write_and_hash_seconds": time.perf_counter() - write_start,
                  "peak_allocated_bytes": ms.runtime.max_memory_allocated(), "fp32_metrics": raw_scores,
                  "fp16_rgb_rmse": rmse, "fp16_psnr_delta": error_psnr}
        write_json(path.with_suffix(".json"), record)
        records.append(record)
        print(f'teacher {len(records)}/{args.count} {image_id} {record["dtype"]} {record["seconds"]:.2f}s', flush=True)
        del total, prediction
    report = {"identity": identity, "teacher_count": len(records), "invocation_seconds": time.perf_counter() - started,
              "bytes": sum(row["bytes"] for row in records), "generate_image_seconds": sum(row["seconds"] for row in records),
              "records": [{k: v for k, v in row.items() if k != "identity"} for row in records]}
    write_json(args.run / f"teachers-{args.count:03d}.json", report)


def training_batch(dataset, cache, ids, step, size):
    import numpy as np
    from drct_ms.evaluation import input_from_bgr

    lr, teachers, hr, samples = [], [], [], []
    for index in range(step * size, (step + 1) * size):
        epoch, offset = divmod(index, len(ids))
        order = np.random.default_rng(np.random.SeedSequence([0, epoch, 0])).permutation(len(ids))
        image_id = ids[int(order[offset])]
        rng = np.random.default_rng(np.random.SeedSequence([0, index, 1]))
        low, high, _ = dataset.read_pair(image_id)
        h, w = low.shape[:2]
        y = int(rng.integers((h - PATCH) // WINDOW + 1)) * WINDOW
        x = int(rng.integers((w - PATCH) // WINDOW + 1)) * WINDOW
        flip_x, flip_y, transpose = (bool(flag) for flag in rng.integers(2, size=3))
        cy, cx = 4*y + HR_MARGIN, 4*x + HR_MARGIN
        target = np.load(cache / f"{image_id}.npy", mmap_mode="r", allow_pickle=False)
        if target.shape != (3, 4*h, 4*w):
            raise ValueError(f"Teacher grid mismatch for {image_id}")
        a = input_from_bgr(low[y:y + PATCH, x:x + PATCH])[0]
        b = target[:, cy:cy + 256, cx:cx + 256]
        c = input_from_bgr(high[cy:cy + 256, cx:cx + 256])[0]
        for image, stack in ((a, lr), (b, teachers), (c, hr)):
            image = image[:, ::-1 if flip_y else 1, ::-1 if flip_x else 1]
            stack.append(np.ascontiguousarray(image.transpose(0, 2, 1) if transpose else image, dtype=np.float32))
        samples.append({"id": image_id, "index": index, "lr_top": y, "lr_left": x,
                        "hflip_vflip_transpose": [flip_x, flip_y, transpose]})
    return np.stack(lr), np.stack(teachers), np.stack(hr), samples


def train(args, dataset):
    from drct_ms.evaluation import file_sha256
    from drct_ms.models.drct import DropPath
    from drct_ms.training import Trainer

    teacher_report = read_json(args.run / f"teachers-{args.count:03d}.json")
    ids = [row["id"] for row in teacher_report["records"]]
    cache = args.run / "teachers"
    for image_id in ids:
        if cache_record(cache, image_id, teacher_report["identity"]) is None:
            raise ValueError(f"Missing verified teacher for {image_id}")
    config = {"mode": "pynative", "seed": 0, "lr_patch_size": PATCH, "batch_size": args.batch,
              "learning_rate": 5e-6, "milestones": [], "gamma": 0.5, "betas": [0.9, 0.99],
              "eps": 1e-8, "weight_decay": 0.0, "ema_decay": 0.99, "pixel_loss": "mse"}
    ms, model, info = load_model(OFFICIAL, config["mode"], config["seed"])
    for _, cell in model.cells_and_names():
        if isinstance(cell, DropPath):
            cell.drop_prob = 0.0
    trainer = Trainer(model, config)

    def loss(lr, targets):
        pred = model(lr)[:, :, HR_MARGIN:-HR_MARGIN, HR_MARGIN:-HR_MARGIN]
        return (ms.ops.mean(ms.ops.square(pred - targets[:, :3]))
                + ms.ops.mean(ms.ops.square(pred - targets[:, 3:]))) * 0.5

    from numpy import concatenate

    trainer.grad_fn = ms.value_and_grad(loss, grad_position=None, weights=trainer.optimizer.parameters)
    identity = {"data": dataset.manifest_sha256, "official_ema_sha256": info["checkpoint_sha256"],
                "teacher_cache": {row["id"]: row["sha256"] for row in teacher_report["records"]},
                "sources": {**source_hashes(), "probe": file_sha256(__file__)}, "loss": "0.5 teacher + 0.5 HR MSE"}
    directory = args.run / f"batch{args.batch}"
    output = directory / f"step{args.until:03d}"
    if (output / "report.json").is_file():
        if read_json(output / "report.json")["identity"] != identity:
            raise ValueError("Completed training stage has different provenance")
        return
    if output.exists():
        output.rename(output.with_name(f"{output.name}.partial-{time.time_ns()}"))
    output.mkdir(parents=True)
    started = time.perf_counter()
    prev = directory / f"step{args.resume:03d}"
    resume = trainer.restore(prev / f"step_{args.resume:06d}.ckpt", identity) if args.resume else None
    parameters = model.trainable_params()
    if (len(parameters), sum(p.size for p in parameters)) != (916, 27_580_719):
        raise ValueError("Expected full DRCT-L model")
    rows = []
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    with (output / "train.jsonl").open("w", encoding="utf-8") as log:
        for step in range(trainer.step, args.until):
            before = time.perf_counter()
            lr, target, hr, samples = training_batch(dataset, cache, ids, step, args.batch)
            digests = [batch_hash((lr, target)), batch_hash((lr, hr))]
            if resume and not rows and digests != read_json(prev / "report.json")["next_batch_sha256"]:
                raise ValueError("The resumed LR/teacher/HR batch differs from its saved digest")
            update = trainer.update(lr, concatenate((target, hr), axis=1))
            row = {**update, "batch_sha256": digests, "samples": samples, "wall_seconds": time.perf_counter() - before}
            rows.append(row)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            print(f'batch {args.batch} step {row["step"]}: {row["wall_seconds"]:.3f}s', flush=True)
    saved = trainer.save(output / f"step_{trainer.step:06d}.ckpt", identity)
    lr, target, hr, _ = training_batch(dataset, cache, ids, trainer.step, args.batch)
    write_json(output / "report.json", {"identity": identity, "config": config, "resume": resume,
               "environment": environment(ms, config["mode"]), "checkpoint": saved,
               "next_batch_sha256": [batch_hash((lr, target)), batch_hash((lr, hr))], "rows": rows,
               "steady_step_seconds": statistics.median(row["wall_seconds"] for row in rows[1:]),
               "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in rows),
               "peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in rows),
               "wall_seconds": time.perf_counter() - started})


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("teacher", "train"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--batch", type=int, choices=(2, 4), default=2)
    parser.add_argument("--until", type=int, default=4)
    parser.add_argument("--resume", type=int, default=0)
    args = parser.parse_args()
    args.run = args.run.resolve()
    if not args.run.is_relative_to(WORK) or args.run == WORK or not 1 <= args.count <= 800:
        raise ValueError("Use a persistent work subdirectory and request 1–800 train images")
    if args.phase == "train" and not 0 <= args.resume < args.until - 1:
        raise ValueError("A capacity segment needs at least two updates")
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "command.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dataset = div2k_dataset(args.dataset, SELECTION)
        if args.phase == "teacher":
            teacher(args, dataset, selected_images(dataset))
        else:
            train(args, dataset)


if __name__ == "__main__":
    main()

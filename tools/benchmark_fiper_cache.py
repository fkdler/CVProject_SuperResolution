"""Evaluate the cost and correctness of replaying exact Stage A teacher pairs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

from tools.benchmark_fiper_training import batch_summary, build
from tools.cloud_guard import require_cloud_workspace
from tools.experiment import batch_hash, create_output, read_json, write_json
from tools.study_fiper_direct import PLAN


def digest(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def store_batch(directory, feature, target):
    import numpy as np

    directory.mkdir()
    for label, value in (("feature", feature), ("target", target)):
        with (directory / f"{label}.npy").open("wb") as handle:
            np.save(handle, value, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())


def load_batch(directory, *, evict=False):
    import numpy as np

    arrays = []
    for label in ("feature", "target"):
        with (directory / f"{label}.npy").open("rb") as handle:
            if evict and hasattr(os, "posix_fadvise"):
                os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            arrays.append(np.load(handle, allow_pickle=False))
    return tuple(arrays)


def context_probe(ms, teacher, dataset):
    import numpy as np

    image_id = next(iter(dataset.train_ids))
    lr, _, _ = dataset.read_pair(image_id)
    context = np.ascontiguousarray(lr[:128, :128, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    patch = np.ascontiguousarray(context[:, :, 32:96, 32:96])
    wide_rgb, wide_lr = teacher.forward_with_features(ms.Tensor(context, ms.float32))
    patch_rgb, patch_lr = teacher.forward_with_features(ms.Tensor(patch, ms.float32))
    full = (wide_rgb.asnumpy()[:, :, 128:384, 128:384], wide_lr.asnumpy()[:, :, 32:96, 32:96])
    direct = (patch_rgb.asnumpy(), patch_lr.asnumpy())
    return {"image_id": image_id, "aligned_lr_context": 128, "direct_lr_crop": 64,
            "rgb_max_abs": float(np.max(np.abs(full[0] - direct[0]))),
            "features_max_abs": float(np.max(np.abs(full[1] - direct[1])))}


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(batch=4, plan=PLAN)
    for label in ("resume", "dataset", "holdout-manifest", "parity-report", "output", "reference"):
        parser.add_argument("--" + label, required=True, type=Path)
    args = parser.parse_args()
    output = create_output(args.output)
    cache = output / "cache"
    cache.mkdir()
    ms, teacher, trainers, dataset, config, restored = build(args)
    for index in (1498, 1499):
        lr, _, _ = dataset.batch(index, config)
        tuple(value.asnumpy() for value in teacher.forward_with_features(ms.Tensor(lr, ms.float32)))
    samples = []
    identities = set()
    duplicates = 0
    start = time.perf_counter()
    for offset in range(28):
        began = time.perf_counter()
        lr, hr, audit = dataset.batch(6016 // 4 + offset, config)
        loaded = time.perf_counter()
        target, features = teacher.forward_with_features(ms.Tensor(lr, ms.float32))
        features, target = features.asnumpy(), target.asnumpy()
        generated = time.perf_counter()
        store_batch(cache / str(offset), features, target)
        written = time.perf_counter()
        for sample in audit:
            identity = json.dumps({k: v for k, v in sample.items() if k not in ("global_sample", "epoch")}, sort_keys=True)
            duplicates += int(identity in identities)
            identities.add(identity)
        samples.append({"batch_sha256": batch_hash((lr, hr)), "feature_sha256": digest(features),
                        "target_sha256": digest(target), "data_seconds": loaded - began,
                        "teacher_seconds": generated - loaded, "write_fsync_seconds": written - generated})
    generation_seconds = time.perf_counter() - start

    read_modes = {}
    for label, evict in (("warm_page_cache", False), ("advised_eviction", True)):
        time_list = []
        for offset, expected in enumerate(samples):
            began = time.perf_counter()
            features, target = load_batch(cache / str(offset), evict=evict)
            time_list.append(time.perf_counter() - began)
            if digest(features) != expected["feature_sha256"] or digest(target) != expected["target_sha256"]:
                raise AssertionError("Cache bytes differ on readback")
        read_modes[label] = batch_summary(time_list)

    reference = [json.loads(line) for line in (args.reference / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    if [row["batch_sha256"] for row in reference] != [sample["batch_sha256"] for sample in samples]:
        raise AssertionError("The generated cache does not match the live training crop stream")
    replay_times = []
    max_loss = 0.0
    for offset, earlier in enumerate(reference):
        began = time.perf_counter()
        features, target = load_batch(cache / str(offset))
        losses = {name: trainer.update(features, target)["loss_l1"] for name, trainer in trainers.items()}
        seconds = time.perf_counter() - began
        if offset >= 8:
            replay_times.append(seconds)
        max_loss = max(max_loss, *(abs(loss - earlier["heads"][name]["loss_l1"]) for name, loss in losses.items()))
    replay = batch_summary(replay_times)
    live = read_json(args.reference / "result.json")["phase_seconds"]["seconds"]["mean"]
    payload = sum(path.stat().st_size for path in cache.rglob("*.npy"))
    report = {"restored": restored, "samples": samples, "exact_crop_id_duplicates": duplicates,
              "unique_crops": len(identities), "cache_bytes_with_headers": payload,
              "bytes_per_patch": payload / (28 * 4), "generation_seconds": generation_seconds,
              "generation_per_batch_seconds": generation_seconds / 28, "reads": read_modes,
              "warm_replay_seconds": replay, "warm_replay_patches_per_second": 4 / replay["mean"],
              "matched_live_loss_max_abs": max_loss, "matched_live_seconds": live,
              "one_use_total_per_batch_seconds": generation_seconds / 28 + replay["mean"],
              "reuses_to_break_even": ((generation_seconds / 28) / (live - replay["mean"])
                                       if live > replay["mean"] else None),
              "storage_gib_at_stage_a_steps": {steps: payload / 28 * steps / 1024**3
                                              for steps in (5000, 10000, 50000)},
              "larger_context_crop_vs_direct": context_probe(ms, teacher, dataset)}
    write_json(output / "result.json", report)


if __name__ == "__main__":
    main()

"""Train paired local and global patch-token heads on frozen DRCT-L features on ModelArts."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import (DATASET, OFFICIAL, batch_hash, create_output, div2k_dataset, environment,
                              load_model, read_json, source_hashes, write_json)

PLAN = ROOT / "configs/stage5_03_vit_patch_adapter.json"
BACKEND = "matmul_chunked"
VARIANTS = ("local", "global")


def parameter_digest(model):
    digest = hashlib.sha256()
    for name, parameter in model.parameters_dict().items():
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(parameter.asnumpy().tobytes())
    return digest.hexdigest()


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--pretrained", type=Path, default=OFFICIAL)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = read_json(PLAN)
    config = plan["training"]
    dataset = div2k_dataset(args.dataset, plan)
    ms, backbone, info = load_model(args.pretrained, config["mode"], config["seed"], BACKEND)
    if info["kind"] != "official_conversion":
        raise ValueError("Use the audited official EMA for this experiment")
    import numpy as np
    from drct_ms.checkpoint import load_checkpoint_strict, sha256
    from drct_ms.models.patch_adapter import PatchTokenResidual
    from drct_ms.training import Trainer

    models = {name: PatchTokenResidual(name, **plan["adapter"]) for name in VARIANTS}
    init = {name: p.asnumpy().copy() for name, p in models["local"].parameters_dict().items()}
    for name, p in models["global"].parameters_dict().items():
        p.set_data(ms.Tensor(init[name], ms.float32))
    initialization = parameter_digest(models["local"])
    if parameter_digest(models["global"]) != initialization:
        raise AssertionError("The paired heads must have identical initial parameters")
    trainers = {name: Trainer(model, config) for name, model in models.items()}
    frozen_digest = parameter_digest(backbone)
    output = create_output(args.output)
    common = {
        "base_sha256": info["checkpoint_sha256"],
        "dataset_manifest_sha256": dataset.manifest_sha256,
        "conv_backend": BACKEND,
        "adapter": plan["adapter"],
        "initialization_sha256": initialization,
        "plan_sha256": sha256(PLAN),
        "source_sha256": source_hashes(),
    }
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    started = time.perf_counter()
    initialized_as_identity = {}
    with (output / "train.jsonl").open("w", encoding="utf-8") as log:
        for step in range(plan["total_steps"]):
            lr, hr, samples = dataset.batch(step, config)
            base, features = backbone.forward_with_features(ms.Tensor(lr, ms.float32))
            # The trainers differentiate only their heads with equivalent additive-residual L1 targets.
            residual_target = (ms.Tensor(hr, ms.float32) - base).asnumpy()
            features_host = features.asnumpy()
            if step == 0:
                expected = base.asnumpy()
                for name, model in models.items():
                    actual = (base + model(features)).asnumpy()
                    initialized_as_identity[name] = bool(np.array_equal(actual, expected))
                if not all(initialized_as_identity.values()):
                    raise AssertionError("Zero-initialized heads must reproduce the frozen DRCT-L output exactly")
            row = {"step": step + 1, "samples": samples, "batch_sha256": batch_hash((lr, hr)),
                   "variants": {name: trainer.update(features_host, residual_target) for name, trainer in trainers.items()}}
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if step == 0 or (step + 1) % len(dataset.train_ids) == 0:
                print(json.dumps(row, allow_nan=False), flush=True)

    elapsed = time.perf_counter() - started
    allocated = ms.runtime.max_memory_allocated()
    reserved = ms.runtime.max_memory_reserved()
    if parameter_digest(backbone) != frozen_digest:
        raise AssertionError("Frozen backbone parameters changed during head training")
    artifacts = {}
    for name, trainer in trainers.items():
        if np.array_equal(models[name].qkv.weight.asnumpy(), init["qkv.weight"]):
            raise AssertionError(f"Attention weights did not update in the {name} head")
        path = output / f"{name}_ema.ckpt"
        temporary = path.with_name(f"{name}_partial.ckpt")
        ms.save_checkpoint([{"name": key, "data": value} for key, value in trainer.ema.items()], str(temporary))
        temporary.replace(path)
        reloaded = PatchTokenResidual(name, **plan["adapter"])
        load_checkpoint_strict(reloaded, path)
        if any(not np.array_equal(parameter.asnumpy(), trainer.ema[key].asnumpy())
               for key, parameter in reloaded.parameters_dict().items()):
            raise AssertionError(f"The {name} EMA reloaded with different values")
        metadata = {**common, "kind": "patch_adapter_ema", "attention": name,
                    "completed_steps": trainer.step, "checkpoint_sha256": sha256(path),
                    "parameter_elements": sum(p.size for p in reloaded.get_parameters())}
        write_json(path.with_suffix(".json"), metadata)
        artifacts[name] = metadata
    report = {"plan": plan, "environment": environment(ms, config["mode"], BACKEND),
              "frozen_backbone_parameter_sha256": frozen_digest, "frozen_backbone_unchanged": True,
              "initial_output_bitwise_equal": initialized_as_identity, "artifacts": artifacts,
              "trainer_sha256": sha256(Path(__file__)), "train_ids": dataset.train_ids,
              "training_wall_seconds": elapsed, "allocator_peak_bytes": allocated, "pool_peak_reserved_bytes": reserved}
    write_json(output / "report.json", report)


if __name__ == "__main__":
    main()

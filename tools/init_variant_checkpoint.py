"""Create the Direction-A variant checkpoint from the audited official EMA conversion.

Only the new learnable-scale parameters are added; every other tensor is copied
verbatim from the source checkpoint. No random initialisation is performed.
"""

import argparse
import json
import os
from pathlib import Path

from tools.cloud_guard import ROOT, require_cloud_workspace


def is_variant_parameter(name):
    """Names created only by the learnable_scales variant."""
    return (name.endswith(".attn.temperature") or name.endswith(".gamma1")
            or name.endswith(".gamma2") or name.endswith(".alpha"))


def initial_value_matches(name, value):
    """Every Direction-A knob must sit exactly on its identity value."""
    import numpy as np

    if name.endswith(".alpha"):
        return np.array_equal(value, np.asarray([0.2], dtype=np.float32))
    if name.endswith(".attn.temperature"):
        return np.array_equal(value, np.zeros_like(value))
    return np.array_equal(value, np.ones_like(value))


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "weights/drct_l_x4_params_ema.ckpt")
    parser.add_argument("--network", type=Path, default=ROOT / "configs/drct_l_x4_abl_a.json")
    parser.add_argument("--output", type=Path, default=ROOT / "weights/abl_a/init.ckpt")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(Path("/home/ma-user/work")) or output.suffix != ".ckpt":
        raise ValueError("Output must be a .ckpt under /home/ma-user/work")
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError("Choose a new output; existing checkpoints are not overwritten")

    network = args.network if args.network.is_absolute() else ROOT / args.network
    config = json.loads(network.read_text(encoding="utf-8"))["network_g"]
    if not config.get("learnable_scales"):
        raise ValueError("The target network config must enable learnable_scales")
    pinned = json.loads((ROOT / "reference/manifest.json").read_text(encoding="utf-8"))
    provenance = json.loads(args.source.with_suffix(".json").read_text(encoding="utf-8"))

    from drct_ms.runtime import configure_ascend
    ms = configure_ascend()
    import numpy as np
    from drct_ms.checkpoint import (load_checkpoint_strict, load_checkpoint_with_new_parameters,
                                    sha256)
    from drct_ms.models.drct import DRCT

    source_sha = sha256(args.source)
    if (provenance.get("kind", "official_conversion") != "official_conversion"
            or provenance["branch"] != "params_ema"
            or provenance["checkpoint_sha256"] != source_sha
            or provenance["source_checkpoint_sha256"] != pinned["checkpoint"]["sha256"]):
        raise ValueError("Source checkpoint is not the audited official params_ema conversion")

    reference = DRCT(**provenance["config"])
    variant = DRCT(**config)
    declared = sorted(set(variant.parameters_dict()) - set(reference.parameters_dict()))
    unexpected = [name for name in declared if not is_variant_parameter(name)]
    if unexpected:
        raise ValueError(f"Unexpected new parameters for this variant: {unexpected}")
    if not declared:
        raise ValueError("The target network adds no parameters; nothing to initialise")

    report = load_checkpoint_with_new_parameters(variant, args.source, declared)
    parameters = variant.parameters_dict()
    for name in declared:
        if not initial_value_matches(name, parameters[name].asnumpy()):
            raise ValueError(f"New parameter is not at its identity initialisation: {name}")
    source_state = ms.load_checkpoint(str(args.source))
    for name, value in source_state.items():
        if not np.array_equal(parameters[name].asnumpy(), value.asnumpy()):
            raise ValueError(f"Copied parameter changed during conversion: {name}")

    variant.set_train(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".partial.ckpt")
    ms.save_checkpoint(variant, str(temporary))
    fresh = DRCT(**config)
    load_checkpoint_strict(fresh, temporary)
    for name, value in parameters.items():
        if not np.array_equal(value.asnumpy(), fresh.parameters_dict()[name].asnumpy()):
            raise ValueError(f"Saved checkpoint changed parameter {name}")
    os.replace(temporary, output)

    metadata = {
        "kind": "variant_init",
        "variant": "learnable_scales",
        "branch": "params_ema",
        "config": config,
        "checkpoint_sha256": sha256(output),
        "parent_path": str(args.source),
        "parent_checkpoint_sha256": source_sha,
        "source_checkpoint_sha256": provenance["source_checkpoint_sha256"],
        "source_commit": provenance.get("source_commit"),
        "restored_parameters": report["restored_parameters"],
        "new_parameters": declared,
        "new_parameter_elements": report["new_parameter_elements"],
        "parameter_tensors": len(parameters),
        "parameter_elements": sum(int(p.size) for p in parameters.values()),
        "initialisation": {"gamma1/gamma2": 1.0, "alpha": 0.2, "attn.temperature": 0.0},
        "identity_equivalence": "pending cloud Set14 comparison against Stage3",
        "serialization_roundtrip": "passed",
        "mindspore": ms.__version__,
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: metadata[key] for key in
                      ("checkpoint_sha256", "restored_parameters", "new_parameter_elements",
                       "parameter_tensors", "parameter_elements")}, indent=2))


if __name__ == "__main__":
    main()

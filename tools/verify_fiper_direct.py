"""Cross-framework FP32 checks for the replacement head, run in separate ModelArts environments."""

import argparse
import hashlib
from pathlib import Path

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import OFFICIAL, WORK, create_output, read_json, write_json
from tools.study_fiper_direct import PLAN, VARIANTS, load_backbones, paired_heads, source_identity


SAMPLE_SHAPE = (18, 30, 2, 2, 15)  # HR height, width, band, first row, stop row
E0_SYNTHETIC_SHA = "4e0b419ff1c1c8cf775d49bb873191b6166ed27b1713356aa8f0c48f07c2b5c1"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export(args):
    import numpy as np
    from drct_ms.evaluation import reflect_pad_to_window, unpad_output
    from drct_ms.models.fiper_reconstruction import sample_basis
    from drct_ms.models.primitives import PixelShuffle

    plan = read_json(args.plan)
    ms, teacher, backbone, transfer = load_backbones(args.pretrained, plan["training"]["seed"])
    rng = np.random.default_rng(0)
    original = rng.random((1, 3, 29, 41), dtype=np.float32)
    padded, layout = reflect_pad_to_window(original, 16)
    input_tensor = ms.Tensor(padded, ms.float32)
    official, features = teacher.forward_with_features(input_tensor)
    if hashlib.sha256(official.asnumpy().tobytes()).hexdigest() != E0_SYNTHETIC_SHA:
        raise AssertionError("The refactored E0 must reproduce the Stage5 round-23 synthetic output")
    if not np.array_equal(backbone(input_tensor).asnumpy(), features.asnumpy()):
        raise AssertionError("Partial transfer changed the official LR reconstruction features")

    sample_input = rng.normal(size=(2, 3, 7, 11)).astype(np.float32)
    sample = ms.Tensor(sample_input, ms.float32)

    def sample_loss(x):
        values = sample_basis(x, *SAMPLE_SHAPE)
        return (values * values).mean()

    tensor = rng.normal(size=official.shape).astype(np.float32)
    probe = ms.Tensor(tensor, ms.float32)
    values = {"sample_input": sample_input, "sample": sample_basis(sample, *SAMPLE_SHAPE).asnumpy(),
              "sample_grad": ms.grad(sample_loss)(sample).asnumpy(),
              "features": features.asnumpy(), "probe": tensor}
    src = np.arange(48 * 2 * 3, dtype=np.float32).reshape((1, 48, 2, 3))
    phase = PixelShuffle(4)(ms.Tensor(src, ms.float32)).asnumpy()
    expected = np.empty((1, 3, 8, 12), dtype=np.float32)
    for y in range(4):
        for x in range(4):
            expected[:, :, y::4, x::4] = src[:, 4 * y + x::16]
    if not np.array_equal(phase, expected):
        raise AssertionError("×4 PixelShuffle phase order differs")
    for name, head in paired_heads(ms, plan, 0).items():
        head.set_train(False)

        def loss(lr):
            return (head(lr) * probe).mean()

        unchunked = head(features).asnumpy()
        values[f"{name}_full"] = unchunked
        values[f"{name}_input_grad"] = ms.grad(loss)(features).asnumpy()
        head.chunk_rows = 37  # Deliberately exercise both halos and a short final strip.
        values[f"{name}_strips"] = head(features).asnumpy()
        cropped = unpad_output(values[f"{name}_strips"], layout)
        if cropped.shape != (1, 3, 116, 164):
            raise AssertionError("Odd non-square image did not crop to the original ×4 field")
        for key, value in head.parameters_dict().items():
            values[f"{name}.weight.{key}"] = value.asnumpy()
    out = create_output(args.output)
    np.savez(out / "mindspore.npz", **values)
    write_json(out / "mindspore.json", {"plan_sha256": digest(args.plan), "source_sha256": source_identity(),
                                        "architecture": plan["architecture"], "transfer": transfer,
                                        "mindspore": ms.__version__, "odd_input": list(original.shape),
                                        "padded_input": list(padded.shape), "rgb_phase": "passed",
                                        "e0_synthetic_sha256": E0_SYNTHETIC_SHA,
                                        "fixture_sha256": digest(out / "mindspore.npz")})


def torch_sample(torch, basis, height, width, band, start, stop):
    """Independent sampler using PyTorch's normalized bicubic grid."""
    yy, xx = torch.meshgrid(torch.arange(start, stop, dtype=torch.float32) + 0.5,
                           torch.arange(width, dtype=torch.float32) + 0.5, indexing="ij")
    gy = torch.remainder(yy, height / band) / (height / band / 2) - 1
    gx = torch.remainder(xx, width / band) / (width / band / 2) - 1
    grid = torch.stack((gx, gy), dim=-1).unsqueeze(0).expand(basis.shape[0], -1, -1, -1)
    return torch.nn.functional.grid_sample(basis, grid, mode="bicubic", padding_mode="border", align_corners=False)


def torch_head(torch, source, config, weights, lr, product):
    import torch.nn.functional as F

    def conv(name, x):
        weight, bias = weights[f"{name}.weight"], weights[f"{name}.bias"]
        return F.conv2d(x, weight, bias, padding=weight.shape[2] // 2)

    def stage(prefix, x, nominal):
        batch, channels, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2).contiguous()
        for name, shift in (("local", 0), ("shifted", config["window"] // 2)):
            block = source["SwinTransformerBlock"](channels, (nominal, nominal), config["heads"],
                                                    window_size=config["window"], shift_size=shift, mlp_ratio=2.0)
            with torch.no_grad():
                for key, param in block.named_parameters():
                    if key.endswith(".weight") and key.startswith("norm"):
                        key = key.removesuffix(".weight") + ".gamma"
                    elif key.endswith(".bias") and key.startswith("norm"):
                        key = key.removesuffix(".bias") + ".beta"
                    param.copy_(weights[f"{prefix}.{name}.{key}"])
            block.eval()
            tokens = block(tokens, (h, w))
        out = tokens.transpose(1, 2).reshape(batch, channels, h, w)
        return out, F.pixel_shuffle(conv(f"{prefix}.to_basis", out), 4)

    full, basis_full = stage("basis_full", conv("basis_embed", lr), 64)
    top, bottom = full.chunk(2, dim=2)
    quadrants = torch.cat((*top.chunk(2, dim=3), *bottom.chunk(2, dim=3)), dim=1)
    folded = conv("fold_projection", quadrants).permute(0, 2, 3, 1)
    folded = F.layer_norm(folded, (config["width"],), weights["fold_norm.gamma"], weights["fold_norm.beta"], 1e-5)
    _, basis_half = stage("basis_half", folded.permute(0, 3, 1, 2), 32)
    hr = F.leaky_relu(F.pixel_shuffle(conv("coef_up1", lr), 2), 0.01)
    hr = F.leaky_relu(F.pixel_shuffle(conv("coef_up2", hr), 2), 0.01)
    h, w = hr.shape[2:]
    basis = torch.cat((torch_sample(torch, basis_full, h, w, 1, 0, h),
                       torch_sample(torch, basis_half, h, w, 2, 0, h)), dim=1)
    phases = torch.cat([basis * f for f in config["frequencies"]], dim=1)
    mods = torch.cat((phases.sin(), phases.cos()), dim=1)
    coeff = conv("to_coefficients", hr)
    if product:
        neutral, modulated = torch.split(coeff, (basis.shape[1], mods.shape[1]), dim=1)
        combined = torch.cat((neutral, modulated * mods), dim=1)
    else:
        combined = torch.cat((coeff, mods), dim=1)
    result = conv("to_rgb", F.leaky_relu(conv("project", combined), 0.01))
    return result + torch.tensor([0.4488, 0.4371, 0.4040], dtype=torch.float32).view(1, 3, 1, 1)


def reference(args):
    import numpy as np
    import torch
    from tools.reference_loader import load_reference

    directory = args.run.resolve()
    metadata = read_json(directory / "mindspore.json")
    fixture = directory / "mindspore.npz"
    if metadata["fixture_sha256"] != digest(fixture):
        raise ValueError("MindSpore fixture hash mismatch")
    source = load_reference()
    torch.set_num_threads(2)
    data = {}
    with np.load(fixture, allow_pickle=False) as ms:
        b = torch.tensor(ms["sample_input"], requires_grad=True)
        sampled = torch_sample(torch, b, *SAMPLE_SHAPE)
        data["sample"] = sampled.detach().numpy()
        data["sample_grad"] = torch.autograd.grad(sampled.square().mean(), b)[0].numpy()
        probe = torch.tensor(ms["probe"])
        for name in VARIANTS:
            prefix = f"{name}.weight."
            weights = {key.removeprefix(prefix): torch.tensor(ms[key]) for key in ms.files if key.startswith(prefix)}
            x = torch.tensor(ms["features"], requires_grad=True)
            rgb = torch_head(torch, source, metadata["architecture"], weights, x, name == "factorized")
            data[f"{name}_full"] = rgb.detach().numpy()
            data[f"{name}_input_grad"] = torch.autograd.grad((rgb * probe).mean(), x)[0].numpy()
    path = directory / "torch.npz"
    np.savez(path, **data)
    write_json(directory / "torch.json", {"torch": torch.__version__, "on_device": "ModelArts CPU",
                                          "fixture_sha256": metadata["fixture_sha256"], "torch_sha256": digest(path)})


def compare(args):
    import numpy as np

    run = args.run.resolve()
    ms_meta, torch_meta = (read_json(run / f"{name}.json") for name in ("mindspore", "torch"))
    if (ms_meta["fixture_sha256"] != digest(run / "mindspore.npz")
            or torch_meta["fixture_sha256"] != ms_meta["fixture_sha256"]
            or torch_meta["torch_sha256"] != digest(run / "torch.npz")):
        raise ValueError("Reference data lineage mismatch")

    comparisons = {}

    def check(name, tested, expected, absolute, relative):
        if tested.shape != expected.shape or not (np.isfinite(tested).all() and np.isfinite(expected).all()):
            raise AssertionError(f"Invalid arrays for {name}")
        delta = tested.astype(np.float64) - expected
        max_abs = float(np.max(np.abs(delta)))
        norm = np.linalg.norm(expected.astype(np.float64).ravel())
        rel_l2 = float(np.linalg.norm(delta.ravel()) / max(norm, 1e-30))
        comparisons[name] = {"max_abs": max_abs, "relative_l2": rel_l2,
                             "atol": absolute, "relative_l2_limit": relative,
                             "passed": max_abs <= absolute and rel_l2 <= relative}

    with np.load(run / "mindspore.npz", allow_pickle=False) as ms, np.load(run / "torch.npz", allow_pickle=False) as pt:
        check("bicubic_output", ms["sample"], pt["sample"], 3e-5, 1e-5)
        check("bicubic_gradient", ms["sample_grad"], pt["sample_grad"], 3e-6, 1e-4)
        for name in VARIANTS:
            check(f"{name}_head", ms[f"{name}_full"], pt[f"{name}_full"], 3e-4, 1e-4)
            check(f"{name}_head_gradient", ms[f"{name}_input_grad"], pt[f"{name}_input_grad"], 2e-6, 0.02)
            check(f"{name}_chunking", ms[f"{name}_strips"], ms[f"{name}_full"], 3e-5, 3e-5)
    passed = all(v["passed"] for v in comparisons.values())
    write_json(run / "parity.json", {**ms_meta, "torch_reference": torch_meta, "checks": comparisons, "passed": passed})
    if not passed:
        raise AssertionError(f"FIPER FP32 parity failed: {[k for k, v in comparisons.items() if not v['passed']]}")


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name, function in (("export", export), ("reference", reference), ("compare", compare)):
        cmd = sub.add_parser(name)
        cmd.set_defaults(action=function)
        if name == "export":
            cmd.add_argument("--plan", type=Path, default=PLAN)
            cmd.add_argument("--pretrained", type=Path, default=OFFICIAL)
            cmd.add_argument("--output", type=Path, required=True)
        else:
            cmd.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    if hasattr(args, "run") and not args.run.resolve().is_relative_to(WORK):
        raise ValueError("Reference and evaluation artifacts must live under the persistent work volume")
    args.action(args)


if __name__ == "__main__":
    main()

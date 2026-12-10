"""Verify the Stage 5 round 26 bundle, MATLAB bicubic and the first 200 pairs."""

import argparse
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import re
import time

from tools.cloud_guard import require_cloud_workspace

require_cloud_workspace()

from tools.experiment import ROOT, WORK, read_json, write_json
from tools.fetch_div2k_smoke import BASE
from tools.pack_lsdir_stage5_26 import BLOCK, MANIFEST, bundle_entries, file_digest

PATCH, SCALE, GRID, MARGIN = 96, 4, 16, 64
FIRST_COUNT = 200
DIV2K_SELECTION = ROOT / "configs/div2k_stage6_formal_selection.json"


def work_path(path):
    path = path.resolve()
    if path == WORK or not path.is_relative_to(WORK):
        raise ValueError("Files and outputs must be inside /home/ma-user/work")
    return path


def train_pairs(directory):
    manifest = directory / "manifest.json"
    data = read_json(manifest)
    if (data["dataset"], data["source"], data["scale"], data["degradation"]) != (
            "DIV2K", BASE, SCALE, "official bicubic X4"):
        raise ValueError("Expected the official DIV2K bicubic X4 archive")
    rows = [row for row in data["pairs"] if row["split"] == "train"]
    if [row["id"] for row in rows] != [f"{i:04d}" for i in read_json(DIV2K_SELECTION)["train"]]:
        raise ValueError("Expected all 800 DIV2K training pairs")
    return rows, file_digest(manifest)


def div2k_pair(directory, row):
    from drct_ms.evaluation import read_bgr

    images = {}
    for role in ("lr", "hr"):
        entry = row[role]
        path = (directory / entry["file"]).resolve()
        if not path.is_relative_to(directory) or file_digest(path) != entry["sha256"]:
            raise ValueError(f"DIV2K {row['id']} {role} SHA-256 mismatch")
        images[role] = read_bgr(path)
    hr = modcrop(images["hr"])
    lr = images["lr"]
    if hr.shape[:2] != (lr.shape[0] * SCALE, lr.shape[1] * SCALE):
        raise ValueError(f"DIV2K {row['id']} paired shape mismatch after modcrop")
    return lr, hr


def stratified_div2k(directory, rows, count):
    from tools.fetch_set14 import png_header

    def area(row):
        meta = png_header(directory / row["lr"]["file"])
        return meta["height"] * meta["width"]

    def rank(row):
        return hashlib.sha256(f"stage5-26-v1/DIV2K/{row['id']}".encode("ascii")).digest(), row["id"]

    ranked = sorted(rows, key=lambda row: (area(row), row["id"]))
    strata = [sorted(ranked[start:start + 200], key=rank)[:count // 4] for start in range(0, 800, 200)]
    return [row for group in zip(*strata, strict=True) for row in group]


def modcrop(hr):
    height, width = hr.shape[:2]
    return hr[:height - height % SCALE, :width - width % SCALE]


def read_lsdir_hr(path):
    import cv2
    import numpy as np

    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Cannot decode LSDIR PNG as 8-bit BGR: {path}")
    return image


def extract_first(bundle, run):
    entries = bundle_entries(bundle)
    manifest, _ = next(entries)
    rows = manifest["images"][:FIRST_COUNT]
    wanted = {row["file"] for row in rows}
    (run / "hr").mkdir(exist_ok=True)
    for row, stream in entries:
        if row["file"] not in wanted:
            continue
        target = run / row["file"]
        if target.is_file() and file_digest(target) == row["sha256"]:
            continue
        temporary = target.with_suffix(".png.part")
        output_hash = hashlib.sha256()
        with temporary.open("wb") as output:
            while chunk := stream.read(BLOCK):
                output_hash.update(chunk)
                output.write(chunk)
        if output_hash.hexdigest() != row["sha256"]:
            raise ValueError(f"Bundle PNG SHA-256 mismatch: {row['file']}")
        temporary.replace(target)
    write_json(run / MANIFEST, manifest)
    return rows


class BicubicDownsampler:
    """Apply the official DIV2K uint8 quantization after each bicubic axis."""

    def __init__(self, ms):
        from drct_ms.back_projection import BicubicX4, _cubic

        self.ms = ms
        # The deployed x4 bicubic taps are dyadic, so uint8 half ties can be evaluated exactly.
        self.offsets = tuple(range(-6, 10))
        taps = [_cubic((offset - 1.5) / SCALE) for offset in self.offsets]
        self.denominator = 1 << 20
        taps = [tap / sum(taps) * self.denominator for tap in taps]
        if any(not tap.is_integer() for tap in taps):
            raise ValueError("BicubicX4 taps are no longer exact at this fixed-point denominator")
        self.taps = tuple(map(int, taps))
        self.operator = lru_cache(maxsize=2)(BicubicX4)

    def quantize(self, tensor, source, axis):
        import numpy as np

        raw = tensor.asnumpy()
        codes = np.clip(raw[0, ::-1].transpose(1, 2, 0).astype(np.float64) * 255.0, 0.0, 255.0)
        if not np.isfinite(codes).all():
            raise FloatingPointError("BicubicX4 returned nonfinite values")
        rounded = np.floor(codes + 0.5).astype(np.uint8)
        # Resolve only values for which FP32 roundoff could change the final uint8 code.
        y, x, channel = np.nonzero(np.abs(codes - np.floor(codes) - 0.5) <= (1.0 / 1024))
        if not len(y):
            return rounded, {"near_half_codes": 0, "exact_ties": 0, "rounding_changes": 0}
        offsets = np.asarray(self.offsets, dtype=np.int64)
        taps = np.asarray(self.taps, dtype=np.int64)

        if axis == 0:
            source = source.swapaxes(0, 1)
        length = source.shape[1]
        denominator = self.denominator
        ties = changes = 0
        for start in range(0, len(y), 4096):
            end = start + 4096
            ys, xs, cs = y[start:end], x[start:end], channel[start:end]
            other, coordinate = (xs, ys) if axis == 0 else (ys, xs)
            pos = (SCALE * coordinate[:, None] + offsets) % (2 * length)
            pos = np.minimum(pos, 2 * length - 1 - pos)
            numerator = np.sum(source[other[:, None], pos, cs[:, None]].astype(np.int64) * taps, axis=1)
            ties += int(np.count_nonzero(numerator % denominator == denominator // 2))
            exact = np.clip((numerator + denominator // 2) // denominator, 0, 255).astype(np.uint8)
            changes += int(np.count_nonzero(rounded[ys, xs, cs] != exact))
            rounded[ys, xs, cs] = exact
        return rounded, {"near_half_codes": len(y), "exact_ties": ties, "rounding_changes": changes}

    def __call__(self, hr):
        from drct_ms.evaluation import input_from_bgr

        intermediate, first_rounding = None, None

        def quantize_height(value):
            nonlocal intermediate, first_rounding
            intermediate, first_rounding = self.quantize(value, hr, 0)
            return self.ms.Tensor(input_from_bgr(intermediate), self.ms.float32)

        height, width = hr.shape[:2]
        image = self.ms.Tensor(input_from_bgr(hr), self.ms.float32)
        output = self.operator(height // SCALE, width // SCALE).downsample(image, intermediate=quantize_height)
        lr, last_rounding = self.quantize(output, intermediate, 1)
        return lr, {"height": first_rounding, "width": last_rounding}


def verify_bicubic(directory, rows, run, downsample, identity):
    import numpy as np

    output = run / "bicubic-16.json"
    if output.is_file():
        previous = read_json(output)
        if previous["identity"] == identity and previous["bit_exact"] and len(previous["images"]) == 16:
            return
    selected = stratified_div2k(directory, rows, 16)
    reports = []
    for row in selected:
        observed, hr = div2k_pair(directory, row)
        generated, quantization = downsample(hr)
        difference = np.abs(generated.astype(np.int16) - observed)
        reports.append({"id": row["id"], "hr_sha256": row["hr"]["sha256"], "official_lr_sha256":
                        row["lr"]["sha256"], "shape": list(observed.shape), "different_codes":
                        int(np.count_nonzero(difference)), "mean_abs_code": float(difference.mean()),
                        "max_abs_code": int(difference.max()), "quantization": quantization})
    passed = all(row["different_codes"] == 0 for row in reports)
    write_json(output, {"identity": identity, "bit_exact": passed, "images": reports})
    if not passed:
        raise ValueError("DIV2K bicubic mismatch. See bicubic-16.json; later phases were not run.")


def patch_index(hr):
    import cv2
    import numpy as np
    from drct_ms.evaluation import to_y_channel

    y = to_y_channel(hr)[..., 0] / 255.0
    center = SCALE * PATCH - 2 * MARGIN
    y0 = np.arange(0, len(y) // SCALE - PATCH + 1, GRID, dtype=np.int64) * SCALE + MARGIN
    x0 = np.arange(0, y.shape[1] // SCALE - PATCH + 1, GRID, dtype=np.int64) * SCALE + MARGIN
    if not y0.size or not x0.size:
        raise ValueError("Image cannot provide a full LR96 crop")

    def rectangle_sum(values, height, width):
        integral = cv2.integral(values, sdepth=cv2.CV_64F)
        top, left = y0[:, None], x0[None, :]
        bottom, right = top + height, left + width
        return integral[bottom, right] - integral[top, right] - integral[bottom, left] + integral[top, left]

    horizontal = rectangle_sum(np.square(np.diff(y, axis=1)), center, center - 1)
    vertical = rectangle_sum(np.square(np.diff(y, axis=0)), center - 1, center)
    energy = np.maximum(0.0, horizontal + vertical) / center**2
    candidates = sorted((float(value), iy * GRID, ix * GRID)
                        for (iy, ix), value in np.ndenumerate(energy))
    dropped = len(candidates) // 4
    return {"scanned": len(candidates), "dropped": dropped,
            "patches": [{"y": iy, "x": ix, "energy": value, "weight": math.sqrt(value + 1e-6)}
                        for value, iy, ix in candidates[dropped:]]}


def prepare(args):
    import cv2
    from drct_ms.runtime import configure_ascend
    from tools.experiment import environment

    started = time.perf_counter()
    if not re.fullmatch(r"[0-9a-f]{64}", args.archive_sha256) or file_digest(args.archive) != args.archive_sha256:
        raise ValueError("Transferred tar does not match the local SHA-256")
    rows, div2k_sha = train_pairs(args.div2k)
    ms = configure_ascend("pynative", 0)
    downsample = BicubicDownsampler(ms)
    identity = {"div2k_manifest_sha256": div2k_sha, "bundle_sha256": args.archive_sha256,
                "source_sha256": {path.name: file_digest(path) for path in (
                    Path(__file__), ROOT / "tools/pack_lsdir_stage5_26.py",
                    ROOT / "src/drct_ms/back_projection.py", ROOT / "src/drct_ms/evaluation.py")},
                "environment": environment(ms, "pynative"), "lr_patch": PATCH, "lr_grid": GRID,
                "hr_center": SCALE * PATCH - 2 * MARGIN}
    verify_bicubic(args.div2k, rows, args.run, downsample, identity)
    print("16 DIV2K LR images are bit exact", flush=True)
    selected = extract_first(args.archive, args.run)
    for directory in ("lr", "index"):
        (args.run / directory).mkdir(exist_ok=True)
    pairs = []
    for row in selected:
        image_id = Path(row["file"]).stem
        hr_file = args.run / row["file"]
        lr_file = args.run / "lr" / f"{image_id}.png"
        index_file = args.run / "index" / f"{image_id}.json"
        if index_file.is_file() and lr_file.is_file():
            cached = read_json(index_file)
            if cached["identity"] != identity or cached["row"]["hr_sha256"] != row["sha256"]:
                raise ValueError(f"Existing cache differs in provenance: {image_id}")
            if cached["row"]["lr_sha256"] != file_digest(lr_file):
                raise ValueError(f"Existing LR PNG SHA-256 mismatch: {image_id}")
            pairs.append({**cached["row"], "index_sha256": file_digest(index_file)})
            continue
        image = read_lsdir_hr(hr_file)
        if list(image.shape[:2]) != [row["height"], row["width"]]:
            raise ValueError(f"Decoded LSDIR dimensions differ from IHDR: {image_id}")
        hr = modcrop(image)
        lr, quantization = downsample(hr)
        okay, buffer = cv2.imencode(".png", lr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not okay:
            raise ValueError(f"Cannot encode LR PNG: {image_id}")
        temporary = lr_file.with_suffix(".png.part")
        temporary.write_bytes(buffer.tobytes())
        temporary.replace(lr_file)
        index = patch_index(hr)
        record = {"id": image_id, "stratum": row["stratum"], "hr": row["file"],
                  "lr": lr_file.relative_to(args.run).as_posix(), "index": index_file.relative_to(args.run).as_posix(),
                  "hr_sha256": row["sha256"], "lr_sha256": file_digest(lr_file), "raw_hr_shape": list(image.shape),
                  "modcrop_hr_shape": list(hr.shape), "lr_shape": list(lr.shape), "quantization": quantization,
                  "scanned": index["scanned"], "retained": len(index["patches"])}
        write_json(index_file, {"identity": identity, "row": record, **index})
        pairs.append({**record, "index_sha256": file_digest(index_file)})
        if len(pairs) % 25 == 0:
            print(f"Prepared {len(pairs)}/{FIRST_COUNT} LR images and patch indexes", flush=True)
    write_json(args.run / "pairs-200.json", {"identity": identity, "count": len(pairs), "pairs": pairs,
               "scanned": sum(row["scanned"] for row in pairs), "retained": sum(row["retained"] for row in pairs)})
    write_json(args.run / "pair-preparation.json", {"elapsed_seconds": time.perf_counter() - started})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("run", "div2k", "archive"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    args = parser.parse_args()
    for attr in ("run", "div2k", "archive"):
        setattr(args, attr, work_path(getattr(args, attr)))
    args.run.mkdir(parents=True, exist_ok=True)
    prepare(args)


if __name__ == "__main__":
    main()

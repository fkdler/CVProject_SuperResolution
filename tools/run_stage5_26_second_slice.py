"""Extend the verified Stage 5 LSDIR cache from 200 to 1,200 pairs on ModelArts."""

import argparse
from collections import Counter
from contextlib import closing
import fcntl
import hashlib
import math
from pathlib import Path
import shutil
import statistics
import time

from tools.cloud_guard import require_cloud_workspace

require_cloud_workspace()

from tools import stage5_26_lsdir_data as first
from tools.experiment import ROOT, environment, read_json, write_json
from tools.fetch_set14 import png_header
from tools.pack_lsdir_stage5_26 import BLOCK, MANIFEST, TOTAL, bundle_entries, file_digest


def extract(args, first_images):
    missing_bytes = 0
    with closing(bundle_entries(args.archive)) as entries:
        manifest, _ = next(entries)
        if read_json(args.run / MANIFEST) != manifest:
            raise ValueError("The tar and the first-slice HR manifest differ")
        for row in manifest["images"]:
            if not (args.run / row["file"]).is_file():
                missing_bytes += row["bytes"]
        if shutil.disk_usage(args.run).free < missing_bytes + 2**30:
            raise OSError("Insufficient cloud disk space for the remaining HR, LR and index files")
        extracted = 0
        for row, stream in entries:
            target = args.run / row["file"]
            if target.is_file() and file_digest(target) == row["sha256"]:
                continue
            if row["file"] in first_images:
                raise ValueError(f"Previously verified HR file differs: {row['file']}")
            temporary = target.with_suffix(".png.part")
            sha = hashlib.sha256()
            with temporary.open("wb") as output:
                while chunk := stream.read(BLOCK):
                    output.write(chunk)
                    sha.update(chunk)
            if sha.hexdigest() != row["sha256"]:
                raise ValueError(f"HR SHA-256 mismatch in the tar: {row['file']}")
            temporary.replace(target)
            extracted += 1
    print(f"Verified {TOTAL} HR files, extracted {extracted}", flush=True)
    return manifest, extracted


def verify_index(run, member, record, identity):
    image_id = Path(member["file"]).stem
    hr_path = run / member["file"]
    lr_file = f"lr/{image_id}.png"
    index_file = f"index/{image_id}.json"
    lr = run / lr_file
    sidecar = run / index_file
    cached = read_json(sidecar)
    if (cached["identity"] != identity or cached["row"] != {k: v for k, v in record.items() if k != "index_sha256"}
            or record["id"] != image_id or record["stratum"] != member["stratum"]
            or (record["hr"], record["lr"], record["index"]) != (member["file"], lr_file, index_file)
            or record["hr_sha256"] != member["sha256"] or file_digest(hr_path) != record["hr_sha256"]
            or file_digest(lr) != record["lr_sha256"] or file_digest(sidecar) != record["index_sha256"]):
        raise ValueError(f"Pair provenance or SHA-256 mismatch: {image_id}")
    h, w = member["height"], member["width"]
    lh, lw = h // first.SCALE, w // first.SCALE
    header = png_header(lr)
    if (record["raw_hr_shape"] != [h, w, 3] or record["modcrop_hr_shape"] != [lh * first.SCALE, lw * first.SCALE, 3]
            or record["lr_shape"] != [lh, lw, 3]
            or (header["height"], header["width"], header["bit_depth"], header["color_type"]) != (lh, lw, 8, 2)):
        raise ValueError(f"Pair dimensions or LR PNG format mismatch: {image_id}")
    patches = cached["patches"]
    expected = ((lh - first.PATCH) // first.GRID + 1) * ((lw - first.PATCH) // first.GRID + 1)
    if (cached["scanned"] != expected or record["scanned"] != expected or cached["dropped"] != expected // 4
            or record["retained"] != len(patches) or len(patches) != expected - expected // 4):
        raise ValueError(f"Patch index count differs from the LR grid: {image_id}")
    coords = set()
    energies = []
    for patch in patches:
        y, x, value = patch["y"], patch["x"], patch["energy"]
        if (type(y) is not int or type(x) is not int or not 0 <= y <= lh - first.PATCH
                or not 0 <= x <= lw - first.PATCH or y % first.GRID or x % first.GRID or (y, x) in coords
                or not math.isfinite(value) or value < 0
                or not math.isclose(patch["weight"], math.sqrt(value + 1e-6), rel_tol=1e-12)):
            raise ValueError(f"Invalid patch coordinates, energy or weight: {image_id}")
        coords.add((y, x))
        energies.append(value)
    return energies


def build_pair(run, member, identity, downsample):
    import cv2

    image_id = Path(member["file"]).stem
    lr_file = f"lr/{image_id}.png"
    index_file = f"index/{image_id}.json"
    lr = run / lr_file
    sidecar = run / index_file
    if not (sidecar.is_file() and lr.is_file()):
        image = first.read_lsdir_hr(run / member["file"])
        if list(image.shape) != [member["height"], member["width"], 3]:
            raise ValueError(f"Decoded dimensions differ from the bundle: {image_id}")
        hr = first.modcrop(image)
        low, quantization = downsample(hr)
        index = first.patch_index(hr)
        okay, buffer = cv2.imencode(".png", low, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not okay:
            raise ValueError(f"Cannot encode LR PNG: {image_id}")
        temporary = lr.with_suffix(".png.part")
        temporary.write_bytes(buffer.tobytes())
        temporary.replace(lr)
        record = {"id": image_id, "stratum": member["stratum"], "hr": member["file"], "lr": lr_file,
                  "index": index_file, "hr_sha256": member["sha256"], "lr_sha256": file_digest(lr),
                  "raw_hr_shape": list(image.shape), "modcrop_hr_shape": list(hr.shape), "lr_shape": list(low.shape),
                  "quantization": quantization, "scanned": index["scanned"], "retained": len(index["patches"])}
        write_json(sidecar, {"identity": identity, "row": record, **index})
    return {**read_json(sidecar)["row"], "index_sha256": file_digest(sidecar)}


def extend(args):
    from drct_ms.runtime import configure_ascend

    started = time.perf_counter()
    run = args.run
    first_manifest = run / "pairs-200.json"
    first_digest = file_digest(first_manifest)
    previous = read_json(first_manifest)
    gate = read_json(run / "bicubic-16.json")
    first_summary = read_json(run / "slice1-summary.json")
    prior = previous["identity"]
    if (first_summary["status"] != "completed" or not gate["bit_exact"] or len(gate["images"]) != 16
            or any(row["different_codes"] for row in gate["images"]) or gate["identity"] != prior
            or len(previous["pairs"]) != first.FIRST_COUNT or previous["count"] != first.FIRST_COUNT
            or prior["bundle_sha256"] != args.archive_sha256 or file_digest(args.archive) != args.archive_sha256):
        raise ValueError("Expected the completed first-slice gate, matching upload and 200 pairs")
    sources = (Path(first.__file__), ROOT / "tools/pack_lsdir_stage5_26.py",
               ROOT / "src/drct_ms/back_projection.py", ROOT / "src/drct_ms/evaluation.py")
    if {path.name: file_digest(path) for path in sources} != prior["source_sha256"]:
        raise ValueError("The first-slice bicubic and patch index sources changed")
    prefix = {row["hr"] for row in previous["pairs"]}
    manifest, extracted = extract(args, prefix)
    if [row["file"] for row in manifest["images"][:first.FIRST_COUNT]] != [row["hr"] for row in previous["pairs"]]:
        raise ValueError("The 200 verified pairs must be the first 200 bundle entries")
    energies = []
    for member, record in zip(manifest["images"][:first.FIRST_COUNT], previous["pairs"], strict=True):
        energies.extend(verify_index(run, member, record, prior))
    print(f"Reused {first.FIRST_COUNT} verified first-slice LR/index pairs", flush=True)
    ms = configure_ascend("pynative", 0)
    if environment(ms, "pynative") != prior["environment"]:
        raise ValueError("The numerical environment differs from the first-slice gate")
    identity = {**prior, "extension_source_sha256": file_digest(Path(__file__)),
                "first_pairs_sha256": first_digest}
    output = run / "pairs-1200.json"
    published = read_json(output) if output.is_file() else None
    if published and (published["identity"] != identity or published["count"] != TOTAL
                      or len(published["pairs"]) != TOTAL
                      or published["pairs"][:first.FIRST_COUNT] != previous["pairs"]):
        raise ValueError("The published 1,200-pair manifest has a different provenance")
    downsample = first.BicubicDownsampler(ms)
    pairs = list(previous["pairs"])
    reused = first.FIRST_COUNT
    for ordinal, member in enumerate(manifest["images"][first.FIRST_COUNT:], first.FIRST_COUNT):
        image_id = Path(member["file"]).stem
        reused += int((run / f"lr/{image_id}.png").is_file() and (run / f"index/{image_id}.json").is_file())
        record = published["pairs"][ordinal] if published else build_pair(run, member, identity, downsample)
        energies.extend(verify_index(run, member, record, identity))
        pairs.append(record)
        if len(pairs) % 50 == 0:
            print(f"Verified {len(pairs)}/{TOTAL} pairs and indexes", flush=True)
    if file_digest(first_manifest) != first_digest:
        raise ValueError("The 200-pair first-slice manifest changed")

    strata = dict(sorted(Counter(str(row["stratum"]) for row in pairs).items()))
    scanned = sum(row["scanned"] for row in pairs)
    retained = sum(row["retained"] for row in pairs)
    if len(pairs) != TOTAL or set(strata.values()) != {TOTAL // 4} or len(strata) != 4 or retained != len(energies):
        raise ValueError("The complete dataset size or index audit is inconsistent")
    write_json(output, {"format": 1, "identity": identity, "count": TOTAL, "pairs": pairs, "scanned": scanned,
                         "retained": retained, "strata": strata, "first_pairs_sha256": first_digest})
    summary = {
        "status": "completed", "count": TOTAL, "strata": strata, "scanned_patches": scanned,
        "retained_patches": retained, "reused_pairs": reused, "generated_pairs": TOTAL - reused,
        "newly_extracted_hr": extracted, "pair_manifest_sha256": file_digest(output),
        "first_pairs_sha256": first_digest, "bundle_sha256": args.archive_sha256,
        "identical_first_pairs": pairs[:first.FIRST_COUNT] == previous["pairs"],
        "verified_files": 3 * TOTAL,
        "verified_bytes": {name: sum((run / row[name]).stat().st_size for row in pairs)
                           for name in ("hr", "lr", "index")},
        "retained_energy": {"min": min(energies), "median": statistics.median(energies), "max": max(energies)},
        "source_sha256": identity["extension_source_sha256"], "environment": prior["environment"],
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(run / "slice2-summary.json", summary)
    print(f"Published {output} ({summary['pair_manifest_sha256']})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    args = parser.parse_args()
    args.run, args.archive = first.work_path(args.run), first.work_path(args.archive)
    with (args.run / "slice1.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        extend(args)


if __name__ == "__main__":
    main()

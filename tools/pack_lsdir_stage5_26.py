"""Pack original LSDIR PNG bytes for Stage 5 round 26 without decoding pixels."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import struct
import tarfile
from tempfile import TemporaryDirectory
import zlib
import zipfile

PNG = b"\x89PNG\r\n\x1a\n"
BLOCK = 1024 * 1024
PREFIX = "stage5-26-v1/"
MANIFEST = "lsdir-1200-hr.manifest.json"
TOTAL = 1200
DEPTHS = {0: {1, 2, 4, 8, 16}, 2: {8, 16}, 3: {1, 2, 4, 8}, 4: {8, 16}, 6: {8, 16}}


class DigestReader:
    def __init__(self, stream):
        self.stream = stream
        self.sha256 = hashlib.sha256()

    def read(self, size=-1):
        data = self.stream.read(size)
        self.sha256.update(data)
        return data


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def png_info(reader, size):
    """Check PNG framing, legal IHDR, chunk CRCs and essential chunk order."""
    def read_exact(count):
        data = reader.read(count)
        if len(data) != count:
            raise ValueError("truncated chunk")
        return data

    if read_exact(8) != PNG:
        raise ValueError("signature")
    remaining = size - 8
    width = height = color = depth = None
    palette = idat_ended = False
    idat_bytes = 0
    while remaining >= 12:
        length, kind = struct.unpack(">I4s", read_exact(8))
        remaining -= 12 + length
        if remaining < 0 or length >= 2**31 or not re.fullmatch(rb"[A-Za-z]{2}[A-Z][A-Za-z]", kind):
            raise ValueError("invalid chunk header")
        crc = zlib.crc32(kind)
        if width is None:
            if kind != b"IHDR" or length != 13:
                raise ValueError("expected IHDR")
            header = read_exact(length)
            crc = zlib.crc32(header, crc)
            width, height, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", header)
            if (not 0 < width < 2**31 or not 0 < height < 2**31 or depth not in DEPTHS.get(color, ())
                    or compression or filtering or interlace not in (0, 1)):
                raise ValueError("invalid IHDR")
        else:
            if kind == b"PLTE":
                if (palette or idat_bytes or color in (0, 4) or not 0 < length <= 768 or length % 3
                        or (color == 3 and length // 3 > 2**depth)):
                    raise ValueError("invalid PLTE")
                palette = True
            elif kind == b"IDAT":
                if idat_ended or (color == 3 and not palette):
                    raise ValueError("invalid IDAT order")
                idat_bytes += length
            elif kind == b"IEND":
                if length or not idat_bytes or remaining:
                    raise ValueError("invalid IEND")
            elif kind[:1].isupper():
                raise ValueError("unexpected critical chunk")
            if kind != b"IDAT" and idat_bytes:
                idat_ended = True
            for offset in range(0, length, BLOCK):
                crc = zlib.crc32(read_exact(min(BLOCK, length - offset)), crc)
        if struct.unpack(">I", read_exact(4))[0] != crc:
            raise ValueError("chunk CRC mismatch")
        if kind == b"IEND":
            return {"width": width, "height": height, "bit_depth": depth, "color_type": color}
    raise ValueError("missing IEND")


def stream_digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def reference_hashes(train_tar, valid_hr, valid_lr, set14):
    groups = {}
    with tarfile.open(train_tar, "r:") as archive:
        manifest = json.load(archive.extractfile("div2k/manifest.json"))
        ids = {f"{i:04d}" for i in range(1, 801)}
        records = [row for row in manifest["pairs"] if row["split"] == "train"]
        if len(records) != len(ids) or {row["id"] for row in records} != ids:
            raise ValueError("Expected the full 800-pair DIV2K training archive")
        # Read in tar order to avoid random disk seeks.
        expected = {f"div2k/{row[role]['file']}": row[role]["sha256"]
                    for row in records for role in ("hr", "lr")}
        checked = {}
        for member in archive:
            if member.name not in expected:
                continue
            if not member.isfile() or member.name in checked:
                raise ValueError(f"Invalid reference member: {member.name}")
            with archive.extractfile(member) as stream:
                checked[member.name] = stream_digest(stream)
        if checked != expected or len(checked) != 1600:
            raise ValueError("DIV2K train bytes differ from the audited manifest")
        groups["DIV2K_train_x4"] = checked
    for role, path, suffix in (("HR", valid_hr, ""), ("LR", valid_lr, "x4")):
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if name.lower().endswith(".png")]
            expected_names = {f"{i:04d}{suffix}.png" for i in range(801, 901)}
            if len(names) != 100 or {PurePosixPath(name).name for name in names} != expected_names:
                raise ValueError(f"Expected all 100 DIV2K validation {role} PNGs")
            checked = {}
            for name in names:
                with archive.open(name) as stream:
                    checked[name] = stream_digest(stream)
            groups[f"DIV2K_valid_{role}"] = checked
    manifest = json.loads((set14 / "manifest.json").read_text(encoding="utf-8"))
    rows = manifest["pairs"]
    if len(rows) != 14 or {row["id"] for row in rows} != {f"img_{i:03d}" for i in range(1, 15)}:
        raise ValueError("Expected all 14 Set14 pairs")
    expected = {row[role]["file"]: row[role]["sha256"] for row in rows for role in ("hr", "lr")}
    checked = {name: file_digest(set14 / name) for name in expected}
    if checked != expected or len(checked) != 28:
        raise ValueError("Set14 bytes differ from the audited manifest")
    groups["Set14_x4"] = checked
    hashes = {digest for group in groups.values() for digest in group.values()}
    return hashes, {name: {"files": len(rows), "sha256_catalog": hashlib.sha256(
        json_bytes(dict(sorted(rows.items())))).hexdigest()} for name, rows in groups.items()}


def scan(source, excluded):
    counts = Counter()
    invalid = []
    rows = []
    names = set()
    with source.open("rb") as raw:
        compressed = DigestReader(raw)
        with gzip.GzipFile(fileobj=compressed, mode="rb") as gzip_stream:
            with tarfile.open(fileobj=gzip_stream, mode="r|", bufsize=BLOCK) as shard:
                for member in shard:
                    if not member.isfile() or not member.name.lower().endswith(".png"):
                        continue
                    counts["png"] += 1
                    name = PurePosixPath(member.name).name
                    if not re.fullmatch(r"[0-9]+\.png", name) or name in names:
                        raise ValueError(f"Unexpected or repeated LSDIR filename: {member.name}")
                    names.add(name)
                    with shard.extractfile(member) as stream:
                        reader = DigestReader(stream)
                        try:
                            info = png_info(reader, member.size)
                        except ValueError as error:
                            invalid.append({"source_member": member.name, "reason": str(error)})
                            continue
                    if min(info["width"], info["height"]) < 512:
                        counts["below_minimum_side"] += 1
                        continue
                    digest = reader.sha256.hexdigest()
                    if digest in excluded:
                        counts["reference_duplicates"] += 1
                        continue
                    rows.append({**info, "file": f"hr/{name}", "source_member": member.name,
                                 "bytes": member.size, "sha256": digest, "selection_sha256":
                                 hashlib.sha256((PREFIX + name).encode("ascii")).hexdigest()})
                    if counts["png"] % 1000 == 0:
                        print(f"Scanned {counts['png']} PNGs", flush=True)
            # Finish gzip CRC checks and include all compressed bytes in the source hash.
            while gzip_stream.read(BLOCK):
                pass
    unique = {}
    for row in sorted(rows, key=lambda row: row["file"]):
        unique.setdefault(row["sha256"], row)
    return list(unique.values()), invalid, {
        "png": counts["png"], "below_minimum_side": counts["below_minimum_side"],
        "invalid_png_structure": len(invalid), "reference_duplicates": counts["reference_duplicates"],
        "shard_duplicates": len(rows) - len(unique), "source_sha256": compressed.sha256.hexdigest()}


def select(rows):
    def area(row):
        return row["width"] * row["height"]

    def information(row):
        return Fraction(row["bytes"], area(row))

    ranked = sorted(rows, key=lambda row: (information(row), row["file"]))
    dropped = len(ranked) * 3 // 10
    remaining = sorted(ranked[dropped:], key=lambda row: (area(row), row["file"]))
    if len(remaining) < TOTAL:
        raise ValueError(f"Only {len(remaining)} eligible PNGs after the 30% information cutoff")
    quartiles = [remaining[len(remaining) * i // 4:len(remaining) * (i + 1) // 4] for i in range(4)]
    strata = []
    selected = []
    for number, group in enumerate(quartiles, 1):
        picked = sorted(group, key=lambda row: (row["selection_sha256"], row["file"]))[:TOTAL // 4]
        strata.append({"stratum": number, "eligible": len(group), "selected": len(picked),
                       "area_min": area(group[0]), "area_max": area(group[-1])})
        selected.append([{**row, "stratum": number, "bytes_per_pixel": float(information(row))}
                         for row in picked])
    return [row for batch in zip(*selected, strict=True) for row in batch], {
        "before_information_filter": len(ranked), "information_dropped": dropped,
        "information_retained": len(remaining), "first_retained_bytes_per_pixel": float(min(map(information, remaining))),
        "strata": strata}


def bundle_entries(path):
    """Yield verified manifest rows and open member streams in tar order."""
    with tarfile.open(path, "r|", bufsize=BLOCK) as archive:
        entry = archive.next()
        if entry is None or entry.name != MANIFEST or not entry.isfile() or entry.size > 8 * BLOCK:
            raise ValueError("Missing bundle manifest")
        with archive.extractfile(entry) as stream:
            manifest = json.load(stream)
        rows = manifest["images"]
        expected = {row["file"]: row for row in rows}
        if (manifest["format"] != 1 or len(rows) != TOTAL or len(expected) != TOTAL
                or len({row["sha256"] for row in rows}) != TOTAL
                or any(not re.fullmatch(r"hr/[0-9]+\.png", name) for name in expected)):
            raise ValueError("Invalid bundle image manifest")
        yield manifest, None
        seen = set()
        for entry in iter(archive.next, None):
            row = expected.get(entry.name)
            if row is None or entry.name in seen or not entry.isfile() or entry.size != row["bytes"]:
                raise ValueError(f"Unexpected tar member: {entry.name}")
            seen.add(entry.name)
            with archive.extractfile(entry) as stream:
                yield row, stream
        if seen != expected.keys():
            raise ValueError("Tar members differ from the bundle manifest")


def pack(args):
    excluded, references = reference_hashes(args.div2k_train_tar, args.div2k_valid_hr_zip,
                                            args.div2k_valid_lr_zip, args.set14)
    print(f"Hashed {sum(row['files'] for row in references.values())} reference PNGs", flush=True)
    before = args.source.stat()
    rows, invalid, scan_report = scan(args.source, excluded)
    selected, selection_report = select(rows)
    manifest = {"format": 1, "source": {"file": args.source.name, "bytes": before.st_size, **scan_report},
                "reference_checks": references, "invalid_pngs": invalid,
                "selection": {"minimum_side": 512, "hash_prefix": PREFIX, **selection_report},
                "images": selected}
    data = json_bytes(manifest)
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    selected_by_member = {row["source_member"]: row for row in selected}
    print(f"Selected {len(selected)} PNGs; writing and verifying the tar", flush=True)
    with TemporaryDirectory(prefix=".lsdir-pack-", dir=output.parent) as temp_dir:
        temporary = Path(temp_dir) / output.name
        with tarfile.open(temporary, "w", format=tarfile.USTAR_FORMAT) as bundle:
            entry = tarfile.TarInfo(MANIFEST)
            entry.size = len(data)
            bundle.addfile(entry, BytesIO(data))
            with gzip.open(args.source, "rb") as gzip_stream:
                with tarfile.open(fileobj=gzip_stream, mode="r|", bufsize=BLOCK) as shard:
                    for member in shard:
                        row = selected_by_member.get(member.name)
                        if row is None:
                            continue
                        entry = tarfile.TarInfo(row["file"])
                        entry.size = row["bytes"]
                        with shard.extractfile(member) as stream:
                            bundle.addfile(entry, stream)
        after = args.source.stat()
        if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
            raise ValueError("Source changed during packing")
        entries = bundle_entries(temporary)
        if next(entries)[0] != manifest:
            raise ValueError("Embedded manifest differs from the selected rows")
        for row, stream in entries:
            if stream_digest(stream) != row["sha256"] or row["sha256"] in excluded:
                raise ValueError(f"Selected PNG or reference check failed: {row['file']}")
        digest = file_digest(temporary)
        size = temporary.stat().st_size
        manifest_file = temporary.with_suffix(".manifest.json")
        checksum = temporary.with_suffix(".tar.sha256")
        manifest_file.write_bytes(data)
        checksum.write_text(f"{digest}  {output.name}\n", encoding="ascii", newline="\n")
        manifest_file.replace(output.with_suffix(".manifest.json"))
        checksum.replace(output.with_suffix(".tar.sha256"))
        temporary.replace(output)
    print(json.dumps({"bytes": size, "sha256": digest, "count": len(selected),
                      "reference_files": sum(row["files"] for row in references.values()),
                      "source": scan_report, "selection": selection_report}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "div2k-train-tar", "div2k-valid-hr-zip", "div2k-valid-lr-zip", "set14", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix != ".tar" or args.output.resolve() == args.source.resolve():
        parser.error("Use a separate .tar output")
    pack(args)


if __name__ == "__main__":
    main()

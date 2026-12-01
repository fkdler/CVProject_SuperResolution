"""Materialize the fixed training split from the verified official ZIPs."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

root = Path.cwd()
out = root / "div2k"
previous = json.loads((out / "validation_source.json").read_text())
selection = json.loads((root / "drct_ms/configs/div2k_stage6_formal_selection.json").read_text())
archives = json.loads((root / "full_div2k_storage.json").read_text())["archives"]
for actual, expected in zip(previous["archives"], archives, strict=True):
    if any(actual[k] != expected[k] for k in ("url", "etag", "bytes")):
        raise ValueError("Archived official dataset identity differs")
valid = [p for p in previous["pairs"] if p["split"] == "valid"]
if [int(row["id"]) for row in valid] != selection["valid"]:
    raise ValueError("Validation split differs")
historic = {item["id"]: item for item in previous["pairs"] if item["split"] == "train"}
pairs = [{"id": f"{i:04d}", "split": "train"} for i in selection["train"]]
if len(pairs) != 800 or selection["train"] != list(range(1, 801)):
    raise ValueError("Expected full official 800-image training split")
for role, expected in zip(("hr", "lr"), archives[:2], strict=True):
    path = root / "archives" / f"train_{role}.ranges.zip"
    if path.stat().st_size != expected["bytes"]:
        raise ValueError(f"Archive length differs: {path}")
    target = out / "train" / role
    target.mkdir(parents=True, exist_ok=True)
    with ZipFile(path) as src:
        for row in pairs:
            image_id = row["id"]
            member = (f"DIV2K_train_HR/{image_id}.png" if role == "hr" else
                      f"DIV2K_train_LR_bicubic/X4/{image_id}x4.png")
            info = src.getinfo(member)
            content = src.read(info)
            digest = sha256(content).hexdigest()
            if image_id in historic and historic[image_id][role]["sha256"] != digest:
                raise ValueError(f"Historical sample differs: {image_id} {role}")
            png = target / f"{image_id}.png"
            temporary = png.with_suffix(".part")
            temporary.write_bytes(content)
            temporary.replace(png)
            row[role] = {"file": png.relative_to(out).as_posix(), "sha256": digest,
                         "bytes": len(content), "zip_member": member, "crc32": info.CRC}
    print(f"Prepared 800 official {role} images", flush=True)
for row in valid:
    for role in ("hr", "lr"):
        actual = sha256((out / row[role]["file"]).read_bytes()).hexdigest()
        if actual != row[role]["sha256"]:
            raise ValueError(f"Validation file checksum differs: {row['id']} {role}")
manifest = {**previous, "pairs": pairs + valid}
part = out / "manifest.part"
part.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
part.replace(out / "manifest.json")
print(f"800 train + 8 valid pairs, manifest sha256={sha256((out/'manifest.json').read_bytes()).hexdigest()}", flush=True)

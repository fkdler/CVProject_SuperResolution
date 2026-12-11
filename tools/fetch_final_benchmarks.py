"""Fetch the immutable SelfExSR ×4 benchmark pairs without decoding pixels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tarfile

from tools.fetch_set14 import ROOT, digest, fetch_dataset


def prepare(name, count, baseline, destination):
    directory = f"data/{name}/image_SRF_4"
    source = {**baseline, "dataset": name, "count": count, "directory": directory,
              "raw_root": baseline["raw_root"].replace(baseline["directory"], directory)}
    data = destination / name
    manifest = fetch_dataset(source, data)
    pairs = manifest["pairs"]
    if [p["id"] for p in pairs] != [f"img_{i:03d}" for i in range(1, count + 1)]:
        raise ValueError(f"Unexpected pair IDs: {name}")
    bundle = destination / f"{name}.tar"
    temporary = bundle.with_suffix(".part")
    with tarfile.open(temporary, "w") as archive:
        archive.add(data / "manifest.json", arcname=f"{name}/manifest.json", recursive=False)
        for pair in pairs:
            for role in ("hr", "lr"):
                entry = pair[role]
                filename = f"{pair['id']}_SRF_4_{role.upper()}.png"
                path = data / filename
                if entry["file"] != filename or entry["png"]["bit_depth"] != 8:
                    raise ValueError(f"Unexpected {name} PNG identity: {filename}")
                archive.add(path, arcname=f"{name}/{filename}", recursive=False)
            hr, lr = (pair[role]["png"] for role in ("hr", "lr"))
            if any(hr[key] != 4 * lr[key] for key in ("width", "height")):
                raise ValueError(f"Unexpected ×4 geometry: {name}/{pair['id']}")
    temporary.replace(bundle)
    return {"dataset": name, "pairs": count, "manifest_sha256": digest(data / "manifest.json"),
            "archive": bundle.name, "archive_sha256": digest(bundle), "bytes": bundle.stat().st_size,
            "source": source}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/final-benchmarks")
    args = parser.parse_args()
    baseline = json.loads((ROOT / "configs/set14_source.json").read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(prepare, name, count, baseline, args.output.resolve())
                 for name, count in (("Set5", 5), ("BSD100", 100), ("Urban100", 100))]
        rows = [task.result() for task in tasks]
    summary = json.dumps(rows, indent=2) + "\n"
    (args.output / "source-archives.json").write_text(summary, encoding="utf-8", newline="\n")
    print(summary)


if __name__ == "__main__":
    main()

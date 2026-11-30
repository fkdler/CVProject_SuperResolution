import concurrent.futures
import json
from pathlib import Path
import shutil
import subprocess

identity = json.loads(Path("full_div2k_storage.json").read_text())["archives"][:2]
destination = Path("archives")
chunk_size = 8 * 1024**2
chunks = destination / "parts"
chunks.mkdir(exist_ok=True)

def fetch(spec):
    name, archive, start, stop = spec
    path = chunks / f"{name}-{start:010d}"
    if path.exists() and path.stat().st_size == stop-start:
        return path
    partial, headers = path.with_suffix(".part"), path.with_suffix(".headers")
    subprocess.run(["curl", "-fLsS", "--connect-timeout", "12", "--max-time", "240", "--retry", "2",
                    "-D", str(headers), "-r", f"{start}-{stop-1}", "-H", f"If-Range: {archive['etag']}",
                    archive["url"], "-o", str(partial)], check=True)
    response = headers.read_text().lower()
    if (f"content-range: bytes {start}-{stop-1}/{archive['bytes']}" not in response
            or f"etag: {archive['etag'].lower()}" not in response or partial.stat().st_size != stop-start):
        raise ValueError(f"Range identity mismatch for {name} at {start}")
    partial.replace(path)
    print(f"{name} {start} {stop}", flush=True)
    return path

archives = dict(zip(("train_lr", "train_hr"), reversed(identity), strict=True))
specs = {name: [(name, archive, start, min(start+chunk_size, archive["bytes"]))
               for start in range(0, archive["bytes"], chunk_size)]
         for name, archive in archives.items()}
with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
    for name, jobs in specs.items():
        specs[name] = [pool.submit(fetch, job) for job in jobs]
    for name, jobs in specs.items():
        temporary = destination / f"{name}.ranges.tmp"
        with temporary.open("wb") as stream:
            for job in jobs:
                with job.result().open("rb") as part:
                    shutil.copyfileobj(part, stream)
        if temporary.stat().st_size != archives[name]["bytes"]:
            raise ValueError(f"Archive length mismatch: {name}")
        temporary.replace(destination / f"{name}.ranges.zip")
        print(f"Complete {name}", flush=True)

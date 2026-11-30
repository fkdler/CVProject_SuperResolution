from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess

root = Path("archives")
parts = root / "parts"
url = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip"
etag = '"d270bcc1-5487e5c18d636"'
size = 3530603713
chunk = 8 * 1024**2
block = 2 * 1024**2
needed = [start for start in range(0, size, chunk)
          if not (parts / f"train_hr-{start:010d}").is_file()]

def transfer(item):
    start, stop = item
    temp = parts / f"retry-{start:010d}.part"
    header = temp.with_suffix(".headers")
    subprocess.run(["curl","-fLsS","--connect-timeout","10","--max-time","75","--retry","2",
                    "-H", f"If-Range: {etag}", "-D", str(header), "-r", f"{start}-{stop-1}",
                    "-o", str(temp), f"{url}?range={start}"], check=True)
    response = header.read_text().lower()
    if (f"content-range: bytes {start}-{stop-1}/{size}" not in response
            or f"etag: {etag}" not in response or temp.stat().st_size != stop-start):
        raise ValueError(f"Invalid range at {start}")
    return start, temp

with ThreadPoolExecutor(max_workers=8) as pool:
    subparts = dict(pool.map(transfer, [(offset, min(offset+block, start+chunk, size))
        for start in needed for offset in range(start, min(start+chunk,size), block)]))
for start in needed:
    path = parts / f"train_hr-{start:010d}"
    temp = path.with_suffix(".retry")
    with temp.open("wb") as out:
        for offset in range(start, min(start+chunk,size), block):
            with subparts[offset].open("rb") as src:
                shutil.copyfileobj(src, out)
    if temp.stat().st_size != min(chunk,size-start):
        raise ValueError(f"Incomplete shard at {start}")
    temp.replace(path)
    print(f"Recovered {start}", flush=True)

tmp = root / "train_hr.retry.tmp"
with tmp.open("wb") as out:
    for start in range(0, size, chunk):
        path = parts / f"train_hr-{start:010d}"
        if path.stat().st_size != min(chunk,size-start):
            raise ValueError(f"Unverified length at {start}")
        with path.open("rb") as src:
            shutil.copyfileobj(src, out)
if tmp.stat().st_size != size:
    raise ValueError("Unverified archive length")
os.replace(tmp, root / "train_hr.ranges.zip")
print("Complete train_hr exact ranges", flush=True)

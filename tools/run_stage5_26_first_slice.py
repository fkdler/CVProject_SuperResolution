"""Run all four checks in Stage 5 round 26 slice 1 on the ModelArts Notebook."""

import argparse
from contextlib import closing
import fcntl
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from tools.cloud_guard import require_cloud_workspace

require_cloud_workspace()

from tools.experiment import OFFICIAL, ROOT, read_json, write_json
from tools.pack_lsdir_stage5_26 import bundle_entries, file_digest
from tools.stage5_26_lsdir_data import FIRST_COUNT, work_path

GIB = 2**30
OOM = re.compile(r"out of memory|memory allocation failed|allocate memory failed|alloc device memory",
                 re.IGNORECASE)


def start_phase(run, label, module, arguments, allow_oom=False):
    command = [sys.executable, "-u", "-m", module, *map(str, arguments)]
    log = run / f"{label}.log"
    with log.open("ab", buffering=0) as stream:
        attempt_start = stream.tell()
        print(f"Starting {label}", flush=True)
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        if allow_oom:
            with log.open("rb") as stream:
                stream.seek(attempt_start)
                if OOM.search(stream.read().decode("utf-8", errors="replace")):
                    return "allocation_failed"
        raise RuntimeError(f"{label} exited {result.returncode}. See {log}")
    return "passed"


def npu_snapshot(path, required=False):
    with path.open("w", encoding="utf-8") as stream:
        subprocess.run(["npu-smi", "info"], stdout=stream, stderr=subprocess.STDOUT, check=required)


def storage_preflight(args):
    with closing(bundle_entries(args.archive)) as entries:
        manifest, _ = next(entries)
    already_extracted = sum((args.run / row["file"]).is_file() for row in manifest["images"][:FIRST_COUNT])
    remaining_hr = sum(row["bytes"] for row in manifest["images"][:FIRST_COUNT]
                       if not (args.run / row["file"]).is_file())
    # Four complete states take about 1.65 GiB. Leave additional space for PNGs and partial artifacts.
    estimated_required = remaining_hr + 4 * GIB
    free = shutil.disk_usage(args.run).free
    write_json(args.run / "storage-preflight.json", {"archive_bytes": args.archive.stat().st_size,
               "existing_hr_files": already_extracted, "remaining_hr_bytes": remaining_hr,
               "estimated_additional_bytes": estimated_required, "free_bytes": free})
    if free < estimated_required:
        raise ValueError(f"Need {estimated_required} available bytes for the first slice; found {free}")


def run_first_slice(args):
    started = time.perf_counter()
    common = ["--run", args.run, "--div2k", args.div2k]
    probe = "tools.stage5_26_lsdir_probe"
    prepare = "tools.stage5_26_lsdir_data"
    summary = args.run / "slice1-summary.json"
    source_paths = (Path(__file__), ROOT / "tools/stage5_26_lsdir_data.py",
                    ROOT / "tools/stage5_26_lsdir_probe.py", ROOT / "tools/pack_lsdir_stage5_26.py")
    status = {"status": "running", "source_sha256": {p.name: file_digest(p) for p in source_paths},
              "device_memory_gib": args.device_memory_gib}
    write_json(summary, status)
    try:
        storage_preflight(args)
        npu_snapshot(args.run / "npu-before.log", required=True)
        start_phase(args.run, "prepare", prepare,
                    [*common, "--archive", args.archive, "--archive-sha256", args.archive_sha256])
        data = read_json(args.run / "pairs-200.json")
        status["data"] = {"bicubic_bit_exact": read_json(args.run / "bicubic-16.json")["bit_exact"],
                          "pairs": data["count"], "scanned_patches": data["scanned"], "retained_patches": data["retained"]}
        start_phase(args.run, "diagnosis", probe, ["diagnosis", *common])
        residual = read_json(args.run / "residual-64-vs-64.json")
        status["residual"] = {key: residual[key] for key in ("summary", "lsdir_minus_div2k_mean_y_mse",
                                                           "lsdir_mean_y_mse_higher")}
        capacity = {}
        status["capacity"] = capacity
        for batch in (2, 4):
            if batch == 4:
                estimated = 2 * max(row["peak_allocated_bytes"] for row in capacity.values()) + 8 * GIB
                status["batch4_estimated_bytes"] = estimated
                if estimated > args.device_memory_gib * GIB:
                    status["batch4"] = "skipped_by_memory_estimate"
                    break
            for step in (4, 8):
                label = f"batch{batch}-step{step}"
                result = start_phase(args.run, label, probe,
                                     ["capacity", *common, "--batch", batch, "--until", step], allow_oom=batch == 4)
                if result != "passed":
                    break
                report = read_json(args.run / f"batch{batch}/step{step:03d}/report.json")
                capacity[label] = {key: report[key] for key in ("steady_step_seconds", "peak_allocated_bytes",
                                                               "peak_reserved_bytes", "resume", "checkpoint")}
            status[f"batch{batch}"] = result
        status["status"] = "completed"
    except Exception as error:
        status.update(status="failed", error=str(error))
        raise
    finally:
        status["elapsed_seconds"] = time.perf_counter() - started
        write_json(summary, status)
        try:
            npu_snapshot(args.run / "npu-after.log")
        except OSError as error:
            print(f"Post-run device snapshot failed: {error}", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("run", "div2k", "archive"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--device-memory-gib", type=int, choices=(32, 64), required=True)
    args = parser.parse_args()
    args.run, args.div2k, args.archive = map(work_path, (args.run, args.div2k, args.archive))
    if not (args.div2k / "manifest.json").is_file() or not OFFICIAL.is_file() or not OFFICIAL.with_suffix(".json").is_file():
        raise FileNotFoundError("Expected the DIV2K manifest and audited official EMA under the configured paths")
    if not args.archive.is_file() or not re.fullmatch(r"[0-9a-f]{64}", args.archive_sha256):
        raise ValueError("Supply the transferred tar and its local SHA-256")
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "slice1.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_first_slice(args)


if __name__ == "__main__":
    main()

"""Run both approved Stage 5 round 26 training segments and their evaluations."""

import argparse
import datetime
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys
import time

from tools.cloud_guard import require_cloud_workspace

require_cloud_workspace()

from tools.experiment import ROOT, read_json, write_json
from tools.stage5_26_lsdir_data import work_path


def run_all(args):
    root = args.run / "slice3"
    status_path = root / "status.json"
    stamp = root / "started.txt"
    if stamp.is_file():
        started = datetime.datetime.fromisoformat(stamp.read_text(encoding="utf-8").strip()).timestamp()
    else:
        started = time.time()
        stamp.write_text(datetime.datetime.now().astimezone().isoformat() + "\n", encoding="utf-8")
    status = {"status": "running", "started_unix_seconds": started, "completed_phases": []}
    write_json(status_path, status)

    def phase(label, module, *options):
        status["current_phase"] = label
        write_json(status_path, status)
        began = time.perf_counter()
        common = ("--run", str(args.run), "--dataset", str(args.dataset))
        command = [sys.executable, "-u", "-m", module, *common, *options]
        log = root / f"{label}.log"
        print(f"Starting {label}", flush=True)
        with log.open("ab", buffering=0) as stream:
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            raise RuntimeError(f"{label} exited with code {result.returncode}. See {log}")
        status["completed_phases"].append({"label": label, "seconds_this_invocation": time.perf_counter() - began})
        write_json(status_path, status)

    try:
        if shutil.disk_usage(root).free < 5 * 2**30:
            raise OSError("At least 5 GiB free is required for full states and evaluation reports")
        # A may have been started on its own while the evaluation entry was being deployed.
        with (args.run / "slice3-device.lock").open("a", encoding="utf-8") as initial:
            fcntl.flock(initial, fcntl.LOCK_EX)
        for step in (256, 512):
            for arm in ("A", "B"):
                phase(f"train-{arm}-{step}", "tools.train_stage5_26_third_slice",
                      "--arm", arm, "--until", str(step))
            phase(f"eval-{step}", "tools.evaluate_stage5_26_third_slice",
                  "--step", str(step), "--history", str(args.history))
            status[f"step{step}_report"] = f"step{step}-evaluation.json"
            write_json(status_path, status)
        final = read_json(root / "step512-evaluation.json")
        status.update(status="completed", promote=final["promote"])
    except Exception as error:
        status.update(status="failed", error=str(error))
        raise
    finally:
        status["elapsed_seconds"] = time.time() - started
        write_json(status_path, status)
        with (root / "npu-after.log").open("w", encoding="utf-8") as stream:
            subprocess.run(["npu-smi", "info"], stdout=stream, stderr=subprocess.STDOUT, check=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    args = parser.parse_args()
    args.run, args.dataset, args.history = map(work_path, (args.run, args.dataset, args.history))
    root = args.run / "slice3"
    root.mkdir(exist_ok=True)
    with (root / "driver.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_all(args)


if __name__ == "__main__":
    main()

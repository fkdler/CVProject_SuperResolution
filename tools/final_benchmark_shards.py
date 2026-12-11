"""Scheduling and artifact checks for the combined round 14 evaluation."""

from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

from tools.experiment import ROOT, read_json, write_json


SLICE1_AUDIT = ROOT / "docs/verification/final-benchmarks/slice1-audit.json"
SLICE1_RECEIPT = SLICE1_AUDIT.with_name("slice1-records.sha256")
HISTORICAL_SET14 = ROOT / "docs/verification/stage5/14-multi-origin-fusion/set14.json"
FOUR_ORIGINS = "four_normalized"
REFERENCES = ("bicubic", "gt", "single", "d4", "r26_b")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pair_key(pair):
    return pair["id"], pair["lr"]["sha256"], pair["hr"]["sha256"]


def row_key(row):
    return row["id"], row["lr_sha256"], row["hr_sha256"]


def build_plan(datasets, visuals, count):
    tasks = []
    for name, dataset in datasets.items():
        for pair in dataset["pairs"]:
            image_id = pair["id"]
            if name == "Set14" and image_id not in visuals[name]:
                continue
            height, width = dataset["lr_shapes"][image_id]
            tasks.append({"dataset": name, "id": image_id, "lr_area": height * width})
    if len(tasks) != 232 or not 1 <= count <= len(tasks):
        raise ValueError(f"Expected 232 fixed tasks and a valid shard count; got {len(tasks)} and {count}")
    tasks.sort(key=lambda task: -task["lr_area"])
    return [tasks[index::count] for index in range(count)]


def shard_path(root, index):
    return root / f"shard-{index:03d}"


@contextmanager
def exclusive_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def validate_checkpoint(state, expected, dataset_pairs, directory):
    if state["identity"] != expected:
        raise ValueError(f"Shard identity or task assignment changed: {directory}")
    tasks, entries = expected["tasks"], state["entries"]
    if len(entries) > len(tasks) or state.get("complete") != (len(entries) == len(tasks)):
        raise ValueError(f"Shard completion and task prefix disagree: {directory}")
    visuals = {tuple(key) for key in expected["visuals"]}
    for task, entry in zip(tasks, entries):
        name, image_id = task["dataset"], task["id"]
        row = entry["row"]
        if (entry["dataset"] != name or row_key(row) != pair_key(dataset_pairs[name][image_id])
                or set(row["scores"]) != {FOUR_ORIGINS}):
            raise ValueError(f"Shard row identity differs: {directory}/{name}/{image_id}")
        if (name, image_id) in visuals:
            image = directory / "visuals" / name / image_id / (FOUR_ORIGINS + ".png")
            if digest(image) != entry["visual_sha256"]:
                raise ValueError(f"Shard visual hash differs: {image}")


def verified_baseline(root, audit_path, name, dataset, official_sha, protocol):
    receipt = dict(line.split()[::-1] for line in SLICE1_RECEIPT.read_text(encoding="utf-8").splitlines())
    if digest(audit_path) != receipt[audit_path.name]:
        raise ValueError("Slice 1 audit hash differs from its tracked receipt")
    audit = read_json(audit_path)
    target = root / "reports" / name / "official/report.json"
    spec = audit["datasets"][name]
    if audit["status"] != "complete" or audit["weights"]["official"]["checkpoint_sha256"] != official_sha:
        raise ValueError("Slice 1 official baseline has different weight provenance")
    if digest(target) != spec["reports"]["official"]["sha256"]:
        raise ValueError(f"Slice 1 report digest differs from its audit: {target}")
    report = read_json(target)
    identity = report["identity"]
    pairs, rows = dataset["pairs"], report["rows"]
    if (not report["complete"] or identity["dataset"] != name or identity["group"] != "official"
            or identity["scope"] != "full_dataset" or identity["weights"] != {"official": official_sha}
            or identity["dataset_manifest_sha256"] != dataset["audit"]["manifest_sha256"]
            or identity["protocol"] != protocol or list(map(row_key, rows)) != list(map(pair_key, pairs))):
        raise ValueError(f"Slice 1 baseline inputs or protocol differ: {target}")
    return {row["id"]: row["scores"]["single"] for row in rows}


def verified_visuals(root, visuals):
    receipt = dict(line.split()[::-1] for line in SLICE1_RECEIPT.read_text(encoding="utf-8").splitlines())
    manifest = root / "slice1-run/slice1-members.json"
    if digest(manifest) != receipt[manifest.name]:
        raise ValueError("Slice 1 visual manifest digest differs from its audit")
    hashes = {item["path"]: item["sha256"] for item in read_json(manifest)}
    for name, image_ids in visuals.items():
        for image_id in image_ids:
            for label in REFERENCES:
                rel = f"visuals/{name}/{image_id}/{label}.png"
                path = root / rel
                if digest(path) != hashes[rel]:
                    raise ValueError(f"Slice 1 visual differs from its audit: {path}")


def launch_shards(args, root, plan):
    visible = os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    if visible and not set(map(str, range(args.num_shards))).issubset(visible.split(",")):
        raise ValueError("The inherited device list does not cover the requested logical device IDs")
    with exclusive_lock(root / ".launch.lock"):
        started = time.time()
        workers = []
        write_json(root / "plan.json", {"shards": [
            {"index": index, "images": len(tasks), "lr_area": sum(task["lr_area"] for task in tasks),
             "tasks": tasks} for index, tasks in enumerate(plan)]})
        try:
            for index in range(args.num_shards):
                directory = shard_path(root, index)
                directory.mkdir(exist_ok=True)
                command = [sys.executable, "-u", "-m", "tools.evaluate_final_benchmarks", "--slice", "23",
                           "--num-shards", str(args.num_shards), "--shard-index", str(index),
                           "--data", str(args.data), "--output", str(args.output)]
                env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(index))
                env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
                with (directory / "worker.log").open("a", encoding="utf-8") as log:
                    log.write(f"\nWorker attempt at {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
                    log.flush()
                    worker = subprocess.Popen(command, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT)
                workers.append(worker)
                print(f"Shard {index}, NPU {index}, PID {worker.pid}, {len(plan[index])} images", flush=True)
            statuses = [worker.wait() for worker in workers]
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.terminate()
                    worker.wait()
        write_json(root / "launch.json", {"started_unix_seconds": started, "finished_unix_seconds": time.time(),
                                          "workers": statuses})
        if any(statuses):
            raise RuntimeError(f"Worker exit codes {statuses}; inspect the per-shard worker.log before resuming")

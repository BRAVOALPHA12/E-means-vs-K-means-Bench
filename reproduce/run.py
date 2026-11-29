"""Isolated, resumable V2.1 stages; no publication generation or legacy writes."""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import json
import os
import subprocess
import sys
import unittest
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from common import (
    DATA,
    EXPERIMENT,
    FIXTURE,
    OUT,
    PLAN,
    PROFILE,
    ROOT,
    STUDY,
    canonical_dataset,
    check_workspace,
    job_name,
    jobs,
    protected_hashes,
    read,
    sha,
    write,
)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sources():
    paths = list(STUDY.glob("*.py")) + list(STUDY.glob("*.ps1"))
    paths += [STUDY / name for name in ["pyproject.toml", "uv.lock"]]
    paths += list((STUDY / "protocols").glob("*"))
    paths += list((ROOT / "scripts").glob("*repro*.ps1"))
    packages = Path(sys.prefix) / "Lib/site-packages"
    for relative in ["flash_kmeans", "faiss/contrib/e_means"]:
        paths += list((packages / relative).rglob("*.py"))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths)}


def inputs():
    paths = list((DATA / "features").glob("*.json"))
    for dataset in PLAN["datasets"]:
        paths += [DATA / dataset / p for p in ["splits.npz", "split_manifest.json", "catalog.json"]]
    paths += [DATA / "assets/receipt.json"]
    result = {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}
    for dataset in PLAN["datasets"]:
        for encoder in PLAN["encoders"]:
            meta = read(DATA / "features" / f"{canonical_dataset(dataset)}_{encoder}.json")
            if sha(ROOT / meta["path"]) != meta["features_sha256"]:
                raise ValueError("Feature bytes changed: " + meta["path"])
            result[meta["path"]] = meta["features_sha256"]
    return result


def freeze():
    """Freeze source, inputs and installed distributions before any timed fit."""
    path = OUT / "run_manifest.json"
    identity = {
        "experiment": EXPERIMENT,
        "fixture": FIXTURE,
        "resolved_plan": PLAN,
        "profile": PROFILE,
        "sources": sources(),
        "inputs": inputs(),
        "distributions": {
            d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
        },
    }
    if path.exists():
        existing = read(path)
        if existing["identity"] != identity:
            raise RuntimeError(
                "Frozen run identity changed; keep this run intact and use a new study directory"
            )
        return existing
    archive = OUT / "source_snapshot.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as snapshot:
        for relative in identity["sources"]:
            snapshot.write(ROOT / relative, relative)
    receipt = {
        "started_utc": utc(),
        "identity": identity,
        "protected_hashes": protected_hashes(),
        "source_snapshot_sha256": sha(archive),
        "historical_fit_times_reused": False,
    }
    write(path, receipt)
    return receipt


def assert_frozen_sources():
    path = OUT / "run_manifest.json"
    if path.exists() and read(path)["identity"]["sources"] != sources():
        raise RuntimeError("Source differs from the frozen timing protocol")


def valid_fit(spec):
    path = OUT / "fits" / (job_name(spec) + ".json")
    if not path.exists():
        return False
    record = read(path)
    centroid = OUT / "centroids" / (job_name(spec) + ".npy")
    if (
        record.get("status") != "complete"
        or not centroid.exists()
        or sha(centroid) != record["centroids_sha256"]
    ):
        raise ValueError("Invalid completed fit: " + job_name(spec))
    if any(record[key] != value for key, value in spec.items()):
        raise ValueError("Fit specification changed")
    return True


def status(phase, **values):
    write(
        OUT / "status.json",
        {
            "status": "running",
            "phase": phase,
            "updated_utc": utc(),
            "worker_pid": os.getpid(),
            "profile": PROFILE,
            **values,
        },
    )


def train():
    check_workspace()
    freeze()
    tasks = list(jobs())
    completed = sum(valid_fit(spec) for spec in tasks)
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for spec in tasks:
        if valid_fit(spec):
            continue
        check_workspace()
        assert_frozen_sources()
        status("train", completed_fits=completed, total_fits=len(tasks), active_fit=job_name(spec))
        with (logs / (job_name(spec) + ".log")).open("a", encoding="utf-8") as stream:
            subprocess.run(
                [sys.executable, str(STUDY / "training.py"), "--spec", json.dumps(spec)],
                check=True,
                stdout=stream,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
            )
        if not valid_fit(spec):
            raise RuntimeError("Worker did not save its fit")
        completed += 1
    status("train_complete", completed_fits=completed, total_fits=len(tasks))


@contextlib.contextmanager
def exclusive():
    """OS lock releases automatically if the detached controller exits."""
    import msvcrt

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "controller.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("This V2.1 profile already has an active controller") from error
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def offline_checks():
    suite = unittest.defaultTestLoader.discover(str(STUDY), pattern="test_*.py")
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    if not outcome.wasSuccessful():
        raise RuntimeError("Offline checks failed")
    write(
        OUT / "offline_checks.json",
        {
            "status": "passed",
            "tests": outcome.testsRun,
            "checked_utc": utc(),
            "sources": sources(),
            "benchmark_executed": False,
        },
    )


def perform(stage):
    if stage == "check":
        offline_checks()
        return
    check_workspace()
    assert_frozen_sources()
    if (
        stage in {"assets", "data", "gpu-check", "features"}
        and (OUT / "run_manifest.json").exists()
    ):
        freeze()
        return
    if stage == "assets":
        from assets import prepare

        prepare()
    elif stage == "data":
        from datasets import prepare_flowers, prepare_sop

        if any(name.startswith("sop") for name in PLAN["datasets"]):
            prepare_sop()
        if "flowers102" in PLAN["datasets"]:
            prepare_flowers()
    elif stage == "gpu-check":
        subprocess.run([sys.executable, str(STUDY / "training.py"), "--gpu-check"], check=True)
    elif stage == "features":
        seen = set()
        for dataset in PLAN["datasets"]:
            for encoder in PLAN["encoders"]:
                from common import canonical_dataset

                key = (canonical_dataset(dataset), encoder)
                if key in seen:
                    continue
                seen.add(key)
                status("features", dataset=dataset, encoder=encoder)
                subprocess.run(
                    [
                        sys.executable,
                        str(STUDY / "features.py"),
                        "--dataset",
                        dataset,
                        "--encoder",
                        encoder,
                    ],
                    check=True,
                )
    elif stage == "train":
        train()
    elif stage in {"select", "score", "search", "report"}:
        freeze()
        if stage == "select":
            from training import select_all

            select_all()
        elif stage == "score":
            if EXPERIMENT == "v2_1":
                subprocess.run([sys.executable, str(STUDY / "training.py"), "--score"], check=True)
        elif stage == "search":
            from search import evaluate_all

            evaluate_all()
        else:
            from report import build

            build()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=[
            "plan",
            "check",
            "assets",
            "data",
            "gpu-check",
            "features",
            "train",
            "select",
            "score",
            "search",
            "report",
            "all",
            "fixture",
        ],
        default="plan",
    )
    args = parser.parse_args()
    if args.stage == "plan":
        print(json.dumps({"profile": PROFILE, "fits": len(list(jobs())), "plan": PLAN}, indent=2))
        return
    # Imports stay lightweight until a heavy stage is explicitly requested.
    before = protected_hashes()
    stages = (
        [
            "check",
            "assets",
            "data",
            "gpu-check",
            "features",
            "train",
            "select",
            "score",
            "search",
            "report",
        ]
        if args.stage in {"all", "fixture"}
        else [args.stage]
    )
    if args.stage == "fixture":
        from fixture import prepare

        prepare()
        stages = ["check", "train", "select", "score", "search", "report"]
    with exclusive():
        try:
            for stage in stages:
                status(stage, started_utc=utc())
                print(f"{utc()} {PROFILE}: {stage}", flush=True)
                perform(stage)
            unchanged = before == protected_hashes()
            if not unchanged:
                raise RuntimeError(
                    "A protected publication changed during this run; "
                    "this suite never writes those files"
                )
            write(
                OUT / "status.json",
                {
                    "status": "complete",
                    "phase": "finished",
                    "stage": args.stage,
                    "profile": PROFILE,
                    "finished_utc": utc(),
                    "worker_pid": os.getpid(),
                    "publication_files_unchanged": unchanged,
                },
            )
        except Exception as error:
            write(
                OUT / "status.json",
                {
                    "status": "failed",
                    "phase": stage,
                    "updated_utc": utc(),
                    "worker_pid": os.getpid(),
                    "error": str(error),
                    "publication_files_unchanged": before == protected_hashes(),
                },
            )
            raise


if __name__ == "__main__":
    main()

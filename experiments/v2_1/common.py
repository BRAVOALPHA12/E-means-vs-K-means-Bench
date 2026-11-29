"""Paths, isolation checks and immutable provenance for the prepared V2.1 suite."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
DATA = ROOT / "data/v2_1"
PROFILE = os.environ.get("EMEANS_V21_PROFILE", "full")
if PROFILE not in {"full", "smoke"}:
    raise ValueError("Unknown V2.1 profile")
OUT = STUDY / ("results" if PROFILE == "full" else "smoke_results")
PLAN = json.loads((STUDY / "plan.json").read_text(encoding="utf-8"))
SOP_DATA = ROOT / "data/v2/stanford_online_products"


def sha(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    if not path.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Output escapes project workspace")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    for attempt in range(8):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    raise PermissionError("Cannot atomically replace " + str(path))


def save_arrays(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def budget_guard():
    location = ROOT / PLAN["active_budget_run"]
    if location.exists() and read(location).get("status") == "running":
        raise RuntimeError(
            "The latency-budget comparison is active. Heavy preparation and timed runs "
            "are deferred; offline checks and plan inspection remain available."
        )


def protected_hashes():
    paths = [ROOT / "README.md", ROOT / "REPORT.md", ROOT / ".gitignore"]
    paths += [
        p
        for p in (ROOT / "publishing").rglob("*")
        if p.is_file() and p.suffix in {".md", ".txt", ".tmpl", ".json"}
    ]
    paths += list((ROOT / "dist").glob("*.zip"))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(paths)) if p.exists()}


def legacy_fit():
    # Reuse the existing function, never its CLI or file-writing entry point.
    if os.environ.get("TRITON_F32_DEFAULT") != "ieee":
        raise RuntimeError("Launch with run.ps1 so FP32 Triton arithmetic is explicitly IEEE")
    directory = str(ROOT / "experiments/v2_flash")
    if directory not in sys.path:
        sys.path.insert(0, directory)
    module = importlib.import_module("fit_one")
    if module.PLAN["batch_law"] != PLAN["batch_law"]:
        raise RuntimeError("Shared fit helper has a different batch law")
    return module


def search_engine():
    # These functions are pure with respect to benchmark output paths.
    directory = str(ROOT / "experiments/v2_budget")
    if directory not in sys.path:
        sys.path.insert(0, directory)
    module = importlib.import_module("budget_core")
    for key in ["batch_threads", "single_query_threads", "batch_repeats", "latency_repeats"]:
        if module.PLAN[key] != PLAN[key]:
            raise RuntimeError("Shared search engine settings differ: " + key)
    return module


def jobs(profile=PROFILE):
    for dataset, config in PLAN["datasets"].items():
        for encoder in PLAN["encoders"]:
            for precision in PLAN["precisions"]:
                for k in config["clusters"]:
                    for seed in PLAN["optimizer_seeds"]:
                        if profile == "smoke" and (
                            precision != "bf16"
                            or seed != PLAN["optimizer_seeds"][0]
                            or k != config["clusters"][0]
                        ):
                            continue
                        cell = []
                        for method, budgets in [
                            ("flash", PLAN["flash_iterations"]),
                            ("emeans", PLAN["emeans_epochs"]),
                        ]:
                            for budget in budgets:
                                cell.append(
                                    dict(
                                        dataset=dataset,
                                        encoder=encoder,
                                        precision=precision,
                                        k=k,
                                        seed=seed,
                                        method=method + "_" + precision,
                                        budget=budget,
                                        workload=dataset + "_" + encoder,
                                    )
                                )
                        if seed % 2:
                            cell = (
                                cell[len(PLAN["flash_iterations"]) :]
                                + cell[: len(PLAN["flash_iterations"])]
                            )
                        yield from cell


def job_name(spec):
    return (
        f"{spec['dataset']}_{spec['encoder']}_{spec['precision']}_k{spec['k']}_s{spec['seed']}_"
        f"{spec['method'].split('_')[0]}_b{spec['budget']}"
    )


def load_split(dataset):
    with np.load(DATA / dataset / "splits.npz") as archive:
        return {key: archive[key] for key in archive.files}


def load_features(dataset, encoder):
    metadata = read(DATA / "features" / (dataset + "_" + encoder + ".json"))
    path = ROOT / metadata["path"]
    return np.load(path, mmap_mode="r"), metadata

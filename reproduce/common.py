"""Standalone experiment contexts: bundled protocols, own data and fresh outputs."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import time
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parent
PROTOCOLS = STUDY / "protocols"
EXPERIMENT = os.environ.get("EMEANS_EXPERIMENT", "v2_1")
PROFILE = os.environ.get("EMEANS_PROFILE", "smoke")
if EXPERIMENT not in {"v2", "v2_1", "budget"} or PROFILE not in {"full", "smoke"}:
    raise ValueError("Unknown experiment/profile")
DATA = ROOT / os.environ.get("EMEANS_DATA", "data/reproduce/" + EXPERIMENT)
OUT = ROOT / os.environ.get("EMEANS_RESULTS", "results/reproductions/" + EXPERIMENT + "/" + PROFILE)
RAW = ROOT / "data/reproduce/assets"
PLAN = json.loads((PROTOCOLS / "v2_1.json").read_text())
ORIGINAL = json.loads((PROTOCOLS / (EXPERIMENT + ".json")).read_text())
if EXPERIMENT in {"v2", "budget"}:
    config = copy.deepcopy(PLAN["datasets"]["sop"])
    PLAN["datasets"] = {"sop": config, "sop_long_tail": copy.deepcopy(config)}
    PLAN["encoders"] = {"resnet18": PLAN["encoders"]["resnet18"]}
    if EXPERIMENT == "v2":
        PLAN["flash_iterations"] = ORIGINAL["flash_iterations"]
        PLAN["emeans_epochs"] = ORIGINAL["emeans_epochs"]
    else:
        PLAN["flash_iterations"] = [25]
        PLAN["candidate_budgets"] = ORIGINAL["candidate_budgets"]
    PLAN["control_nprobe"] = ORIGINAL.get("control_nprobe", ORIGINAL.get("nprobe", [1, 4, 16, 64]))
FIXTURE = os.environ.get("EMEANS_FIXTURE") == "1"
if FIXTURE:
    wanted_dataset = os.environ.get("EMEANS_DATASET", "all")
    chosen = (
        ("flowers102" if EXPERIMENT == "v2_1" else "sop")
        if wanted_dataset == "all"
        else wanted_dataset
    )
    PLAN["datasets"] = {chosen: PLAN["datasets"][chosen]}
    for config in PLAN["datasets"].values():
        config["clusters"] = [32]
    if os.environ.get("EMEANS_ENCODER", "all") == "all":
        PLAN["encoders"] = {"resnet18": PLAN["encoders"]["resnet18"]}
for key, variable in [("datasets", "EMEANS_DATASET"), ("encoders", "EMEANS_ENCODER")]:
    requested = os.environ.get(variable, "all")
    if requested != "all":
        if requested not in PLAN[key]:
            raise ValueError("Unsupported " + key + ": " + requested)
        PLAN[key] = {requested: PLAN[key][requested]}
precision = os.environ.get("EMEANS_PRECISION", "all")
if precision != "all":
    if precision not in PLAN["precisions"]:
        raise ValueError("Unknown precision")
    PLAN["precisions"] = [precision]
if PROFILE == "smoke":
    PLAN["optimizer_seeds"] = [10]
    if precision == "all":
        PLAN["precisions"] = ["bf16"]
    for config in PLAN["datasets"].values():
        config["clusters"] = config["clusters"][:1]


def check_workspace():
    for path in [DATA, OUT, RAW]:
        if not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError("Data/results must remain inside the project")


check_workspace()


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
        raise ValueError("Output escapes project")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    for attempt in range(8):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    raise PermissionError("Cannot replace " + str(path))


def save_arrays(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def protected_hashes():
    paths = [ROOT / "README.md", ROOT / "REPORT.md", ROOT / ".gitignore"]
    paths += [
        p
        for p in (ROOT / "publishing").rglob("*")
        if p.is_file() and p.suffix in {".md", ".txt", ".tmpl", ".json"}
    ]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths if p.exists()}


def legacy_fit():
    if os.environ.get("TRITON_F32_DEFAULT") != "ieee":
        raise RuntimeError("Use scripts/reproduce.ps1 to enforce IEEE FP32")
    return importlib.import_module("fit_backend")


def search_engine():
    return importlib.import_module("search_backend")


def canonical_dataset(dataset):
    return "sop" if dataset.startswith("sop") else dataset


def jobs(profile=PROFILE):
    published = read(PROTOCOLS / "budget_selected.json") if EXPERIMENT == "budget" else []
    for dataset, config in PLAN["datasets"].items():
        for encoder in PLAN["encoders"]:
            for precision in PLAN["precisions"]:
                for k in config["clusters"]:
                    for seed in PLAN["optimizer_seeds"]:
                        workload = "category_long_tail" if dataset == "sop_long_tail" else "natural"
                        budgets = PLAN["emeans_epochs"]
                        if EXPERIMENT == "budget" and FIXTURE:
                            budgets = [3]
                        elif EXPERIMENT == "budget":
                            pair = next(
                                p
                                for p in published
                                if (p["precision"], p["workload"], p["k"], p["seed"])
                                == (precision, workload, k, seed)
                            )
                            budgets = [pair["crossing_epochs"]]
                        cell = []
                        for method, values in [
                            ("flash", PLAN["flash_iterations"]),
                            ("emeans", budgets),
                        ]:
                            for budget in values:
                                cell.append(
                                    dict(
                                        dataset=dataset,
                                        encoder=encoder,
                                        precision=precision,
                                        k=k,
                                        seed=seed,
                                        method=method + "_" + precision,
                                        budget=budget,
                                        workload=workload,
                                    )
                                )
                        if EXPERIMENT == "v2" and precision == "bf16":
                            cell.append(
                                {**cell[-1], "method": "emeans_bf16_no_revival", "budget": 5}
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
        f"{spec['method']}_b{spec['budget']:g}"
    )


def load_split(dataset):
    with np.load(DATA / dataset / "splits.npz") as data:
        return {key: data[key] for key in data.files}


def load_features(dataset, encoder):
    metadata = read(DATA / "features" / (canonical_dataset(dataset) + "_" + encoder + ".json"))
    metadata["split_sha256"] = sha(DATA / dataset / "splits.npz")
    return np.load(ROOT / metadata["path"], mmap_mode="r"), metadata

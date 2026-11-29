"""Shared paths, durable records and evaluation for the isolated Version 2 study."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

os.environ["TRITON_F32_DEFAULT"] = "ieee"

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
DATA = ROOT / "data" / "v2" / "stanford_online_products"
FEATURES = DATA / "resnet18_features.npy"
_requested_results = os.environ.get("EMEANS_V2_RESULTS")
RESULTS = (
    (ROOT / _requested_results).resolve()
    if _requested_results
    else STUDY / "results" / "comparison"
)
if not RESULTS.resolve().is_relative_to(ROOT.resolve()):
    raise ValueError("EMEANS_V2_RESULTS must stay inside this project workspace")
PLAN = json.loads((STUDY / "comparison_plan.json").read_text(encoding="utf-8"))


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".writing")
    temporary.write_text(json.dumps(plain(value), indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def records():
    receipt = json.loads((DATA / "dataset_ready.json").read_text(encoding="utf-8"))
    if receipt["status"] != "ready" or not receipt["all_listed_images_verified"]:
        raise RuntimeError("Dataset has not passed validation")
    directory = Path(receipt["dataset_directory"])
    rows = []
    for split in ["train", "test"]:
        lines = (directory / f"Ebay_{split}.txt").read_text(encoding="utf-8-sig").splitlines()
        for line in lines[1:]:
            image_id, product, category, filename = line.split()
            rows.append((int(image_id), int(product), int(category), filename, split))
    if len(rows) != 120053:
        raise RuntimeError("Unexpected metadata row count")
    return directory, rows


def make_splits(rows):
    rng = np.random.default_rng(PLAN["split_seed"])
    train = np.array([i for i, row in enumerate(rows) if row[4] == "train"], dtype=np.int64)
    test = np.array([i for i, row in enumerate(rows) if row[4] == "test"], dtype=np.int64)
    products = np.array([row[1] for row in rows], dtype=np.int64)
    categories = np.array([row[2] for row in rows], dtype=np.int64)
    # Stratify the loss holdout by supercategory. Product labels never enter clustering.
    fit, validation = [], []
    for category in np.unique(categories[train]):
        ids = rng.permutation(train[categories[train] == category])
        nval = max(1, round(len(ids) * PLAN["validation_fraction"]))
        validation.extend(ids[:nval])
        fit.extend(ids[nval:])
    fit, validation = np.sort(fit), np.sort(validation)
    selected_products = rng.choice(np.unique(products[test]), PLAN["query_count"], replace=False)
    queries = np.sort(
        [rng.choice(test[products[test] == product]) for product in selected_products]
    )
    gallery = np.setdiff1d(test, queries)
    if np.intersect1d(fit, validation).size or np.intersect1d(queries, gallery).size:
        raise RuntimeError("Split leakage")
    if np.intersect1d(products[train], products[test]).size:
        raise RuntimeError("Official product classes overlap")
    if not np.isin(products[queries], products[gallery]).all():
        raise RuntimeError("A query product has no gallery image")
    values = dict(
        fit=fit,
        validation=validation,
        query=queries,
        gallery=gallery,
        products=products,
        categories=categories,
    )
    for name in ["fit", "validation"]:
        ids = values[name]
        rare = ids[categories[ids] == PLAN["rare_superclass"]]
        retained = rng.choice(
            rare, max(1, round(len(rare) * PLAN["rare_training_fraction"])), replace=False
        )
        values[f"long_tail_{name}"] = np.sort(
            np.concatenate([ids[categories[ids] != PLAN["rare_superclass"]], retained])
        )
    return values


def load_data(workload):
    features = np.load(FEATURES, mmap_mode="r")
    with np.load(DATA / "splits.npz") as archive:
        splits = {name: archive[name] for name in archive.files}
    prefix = "long_tail_" if workload == "category_long_tail" else ""
    return features, splits, splits[prefix + "fit"], splits[prefix + "validation"]


def job_name(spec):
    budget = str(spec["budget"]).replace(".", "p")
    return f"{spec['workload']}_k{spec['k']}_s{spec['seed']}_{spec['method']}_b{budget}"


def gpu_setup():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; this comparison requires the GPU")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch


def score_centers(features, ids, centers, categories):
    """FP32 nearest-center ranking, FP64 direct residual; outside training timing."""
    import torch

    centers = torch.as_tensor(centers, device="cuda", dtype=torch.float32)
    norms = centers.double().square().sum(1).float()
    losses = []
    for start in range(0, len(ids), 2048):
        x = torch.as_tensor(np.array(features[ids[start : start + 2048]]), device="cuda")
        nearest = (norms[None] - 2 * (x @ centers.T)).argmin(1)
        losses.append((x.double() - centers[nearest].double()).square().sum(1).cpu().numpy())
    loss = np.concatenate(losses)
    groups = {
        str(int(c)): float(loss[categories[ids] == c].mean()) for c in np.unique(categories[ids])
    }
    return {
        "mse": float(loss.mean()),
        "macro_supercategory_mse": float(np.mean(list(groups.values()))),
        "per_supercategory_mse": groups,
        "rows": len(ids),
    }

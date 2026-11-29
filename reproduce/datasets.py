"""Cross-domain splits with validation-only selection and separate final tests."""

from __future__ import annotations

import numpy as np
from common import DATA, EXPERIMENT, PLAN, PROTOCOLS, RAW, read, save_arrays, sha, write


def validate(split, identity_separation):
    names = ["fit", "validation", "clustering_test", "calibration", "evaluation", "gallery"]
    labels = split["labels"]
    for position, name in enumerate(names):
        ids = np.asarray(split[name])
        if not len(ids) or len(np.unique(ids)) != len(ids):
            raise ValueError("Empty or duplicate split: " + name)
        if ids.min() < 0 or ids.max() >= len(labels):
            raise ValueError("Out-of-range source row")
        for other in names[position + 1 :]:
            if np.intersect1d(ids, split[other]).size:
                raise ValueError("Image overlap: " + name + " / " + other)
    query_ids = np.concatenate([split["calibration"], split["evaluation"]])
    if not np.isin(labels[query_ids], labels[split["gallery"]]).all():
        raise ValueError("A query target has no positive in the gallery")
    if identity_separation:
        if np.intersect1d(labels[split["calibration"]], labels[split["evaluation"]]).size:
            raise ValueError("Calibration/evaluation product identities overlap")
        training_labels = labels[np.concatenate([split["fit"], split["validation"]])]
        if np.intersect1d(training_labels, labels[query_ids]).size:
            raise ValueError("Training product identities overlap retrieval targets")
        other = np.concatenate([split["fit"], split["validation"], query_ids, split["gallery"]])
        if np.intersect1d(labels[split["clustering_test"]], labels[other]).size:
            raise ValueError("Final clustering-test identities are not isolated")
    return True


def sop_splits(old, budget_queries):
    rng = np.random.default_rng(PLAN["seed"] + 11)
    labels, categories = old["products"], old["categories"]
    official_test = np.union1d(old["gallery"], old["query"])
    excluded = np.unique(labels[np.concatenate([old["query"], budget_queries])])
    available = np.setdiff1d(np.unique(labels[official_test]), excluded)
    config = PLAN["datasets"]["sop"]
    total = (
        config["clustering_test_products"]
        + config["calibration_queries"]
        + config["evaluation_queries"]
    )
    if len(available) < total:
        raise ValueError("Not enough previously unqueried products for all disjoint splits")
    chosen = rng.choice(available, total, replace=False)
    cluster_classes = chosen[: config["clustering_test_products"]]
    cluster_test = official_test[np.isin(labels[official_test], cluster_classes)]
    query_classes = chosen[config["clustering_test_products"] :]
    query_ids = np.array(
        [rng.choice(official_test[labels[official_test] == c]) for c in query_classes]
    )
    calibration = query_ids[: config["calibration_queries"]]
    evaluation = query_ids[config["calibration_queries"] :]
    gallery = np.setdiff1d(official_test, np.concatenate([cluster_test, query_ids]))
    split = {
        "fit": old["fit"].copy(),
        "validation": old["validation"].copy(),
        "clustering_test": cluster_test,
        "calibration": calibration,
        "evaluation": evaluation,
        "gallery": rng.permutation(gallery),
        "labels": labels,
        "categories": categories,
    }
    validate(split, True)
    return split


def flowers_splits(labels, official_train, official_val, official_test):
    rng = np.random.default_rng(PLAN["seed"] + 22)
    config = PLAN["datasets"]["flowers102"]
    val, final, calibration, evaluation = [], [], [], []
    for category in np.unique(labels):
        candidates = rng.permutation(official_val[labels[official_val] == category])
        nval = config["validation_per_class"]
        if len(candidates) <= nval:
            raise ValueError("Insufficient independent flower validation/test images")
        val.extend(candidates[:nval])
        final.extend(candidates[nval:])
        candidates = rng.permutation(official_test[labels[official_test] == category])
        ncal = config["calibration_queries_per_class"]
        neval = config["evaluation_queries_per_class"]
        if len(candidates) <= ncal + neval:
            raise ValueError("Insufficient flower gallery positives")
        calibration.extend(candidates[:ncal])
        evaluation.extend(candidates[ncal : ncal + neval])
    calibration, evaluation = np.array(calibration), np.array(evaluation)
    split = {
        "fit": np.asarray(official_train),
        "validation": np.array(val),
        "clustering_test": np.array(final),
        "calibration": calibration,
        "evaluation": evaluation,
        "gallery": rng.permutation(
            np.setdiff1d(official_test, np.concatenate([calibration, evaluation]))
        ),
        "labels": labels,
        "categories": labels.copy(),
    }
    validate(split, False)
    return split


def prepare_sop():
    receipt = read(RAW / "sop/dataset_ready.json")
    image_root = receipt["dataset_directory"]
    from pathlib import Path

    rows, labels, categories = [], [], []
    for part in ["train", "test"]:
        lines = (Path(image_root) / f"Ebay_{part}.txt").read_text(encoding="utf-8-sig").splitlines()
        for line in lines[1:]:
            if line.strip():
                _, label, category, path = line.split()
                rows.append(path)
                labels.append(int(label))
                categories.append(int(category))
    if len(rows) != 120053:
        raise ValueError("Unexpected SOP source-row count")
    labels, categories = np.array(labels), np.array(categories)
    name = "sop_v2_1_rows.npz" if EXPERIMENT == "v2_1" else "sop_v2_rows.npz"
    with np.load(PROTOCOLS / name) as archive:
        roles = {key: archive[key] for key in archive.files}
    for dataset in [key for key in PLAN["datasets"] if key.startswith("sop")]:
        if EXPERIMENT == "v2_1":
            split = {**roles, "labels": labels, "categories": categories}
            validate(split, True)
        else:
            prefix = "long_tail_" if dataset == "sop_long_tail" else ""
            split = {
                "fit": roles[prefix + "fit"],
                "validation": roles[prefix + "validation"],
                "natural_validation": roles["validation"],
                "labels": labels,
                "categories": categories,
                "evaluation": roles["query"],
                "gallery": roles["gallery"],
                "calibration": np.empty(0, dtype=np.int64),
            }
            if EXPERIMENT == "budget":
                with np.load(PROTOCOLS / "sop_budget_rows.npz") as archive:
                    for role in ["calibration", "evaluation", "gallery"]:
                        split[role] = archive[role]
            query = np.concatenate([split["calibration"], split["evaluation"]])
            if (
                np.intersect1d(query, split["gallery"]).size
                or not np.isin(labels[query], labels[split["gallery"]]).all()
            ):
                raise ValueError("Invalid independent SOP retrieval protocol")
        directory = DATA / dataset
        save_arrays(directory / "splits.npz", **split)
        write(directory / "catalog.json", {"image_root": str(image_root), "paths": rows})
        write(
            directory / "split_manifest.json",
            {
                "metric": "product identity",
                "source": "bundled row-index protocol plus official SOP metadata",
                "split_sha256": sha(directory / "splits.npz"),
                "sizes": {k: len(v) for k, v in split.items() if k not in {"labels", "categories"}},
            },
        )
        if dataset == "sop_long_tail" and "sop" not in PLAN["datasets"]:
            # Feature extraction uses one canonical image catalog; no earlier run is needed.
            write(DATA / "sop/catalog.json", {"image_root": str(image_root), "paths": rows})
            write(DATA / "sop/split_manifest.json", {"split_sha256": sha(directory / "splits.npz")})


def prepare_flowers():
    from scipy.io import loadmat

    directory = DATA / "flowers102"
    assets = RAW / "flowers102"
    labels = loadmat(assets / "imagelabels.mat", squeeze_me=True)["labels"].astype(np.int64) - 1
    official = loadmat(assets / "setid.mat", squeeze_me=True)
    if len(labels) != 8189 or len(np.unique(labels)) != 102:
        raise ValueError("Unexpected Flowers102 labels")
    train, val, test = [
        np.asarray(official[key], dtype=np.int64) - 1 for key in ["trnid", "valid", "tstid"]
    ]
    if (len(train), len(val), len(test)) != (1020, 1020, 6149):
        raise ValueError("Unexpected Flowers102 official split sizes")
    split = flowers_splits(labels, train, val, test)
    save_arrays(directory / "splits.npz", **split)
    write(
        directory / "catalog.json",
        {
            "image_root": str(assets),
            "paths": [f"jpg/image_{i + 1:05d}.jpg" for i in range(len(labels))],
            "source_labels_sha256": sha(assets / "imagelabels.mat"),
        },
    )
    write(
        directory / "split_manifest.json",
        {
            "metric": "flower category",
            "sizes": {
                name: len(split[name]) for name in split if name not in {"labels", "categories"}
            },
            "split_sha256": sha(directory / "splits.npz"),
            "plan_sha256": sha(PROTOCOLS / "v2_1.json"),
            "class_overlap": (
                "Intentional: category retrieval among known categories; all images are disjoint"
            ),
        },
    )

"""Select representative image subsets and evaluate a frozen-embedding linear probe."""

import hashlib
import json
import time
from collections import defaultdict
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from threadpoolctl import threadpool_limits

from .datasets import image_datasets
from .environment import ROOT, capture_sources, environment
from .experiment import fit, serializable
from .metrics import assign
from .report import _write_csv, bootstrap_median


def representative_indices(
    x: np.ndarray, centers: np.ndarray, budget: int, seed: int
) -> np.ndarray:
    """One nearest member per occupied cluster, then random unseen rows to exact budget."""
    if not 0 < budget <= len(x):
        raise ValueError("Subset budget must lie between 1 and the number of training images")
    distances, labels = assign(x, centers)
    ordered = np.argsort(distances, kind="stable")
    _, first = np.unique(labels[ordered], return_index=True)
    chosen = ordered[first]
    if len(chosen) > budget:
        raise ValueError("More occupied clusters than subset budget")
    if len(chosen) < budget:
        remaining = np.setdiff1d(np.arange(len(x)), chosen)
        fill = np.random.default_rng(seed).choice(remaining, budget - len(chosen), replace=False)
        chosen = np.concatenate([chosen, fill])
    assert len(np.unique(chosen)) == budget
    return chosen


def linear_probe(dataset, indices: np.ndarray) -> dict:
    """Choose regularization on validation accuracy; evaluate test only after choosing."""
    x, y = dataset.train[indices], dataset.y_train[indices]
    if len(np.unique(y)) < 2:
        raise ValueError("A subset must contain at least two classes to train a classifier")
    start = time.perf_counter()
    choices = []
    convergence = []
    for c in [0.1, 1.0, 10.0]:
        model = LogisticRegression(C=c, max_iter=500, solver="lbfgs", random_state=0)
        model.fit(x, y)
        score = accuracy_score(dataset.y_validation, model.predict(dataset.validation))
        choices.append((score, -c, model))
        convergence.append(int(np.max(model.n_iter_)) < model.max_iter)
    _, _, selected = max(choices, key=lambda entry: (entry[0], entry[1]))
    classifier_seconds = time.perf_counter() - start
    prediction = selected.predict(dataset.test)
    recalls = recall_score(
        dataset.y_test, prediction, labels=np.arange(10), average=None, zero_division=0
    )
    rare = dataset.metadata.get("rare_classes", [])
    return {
        "test_accuracy": float(accuracy_score(dataset.y_test, prediction)),
        "test_balanced_accuracy": float(balanced_accuracy_score(dataset.y_test, prediction)),
        "test_macro_f1": float(
            f1_score(dataset.y_test, prediction, average="macro", zero_division=0)
        ),
        "test_rare_recall": float(np.mean(recalls[rare])) if rare else None,
        "per_class_test_recall": recalls.tolist(),
        "selected_class_counts": np.bincount(y, minlength=10).tolist(),
        "classes_retained": len(np.unique(y)),
        "rare_images_retained": int(np.isin(y, rare).sum()) if rare else None,
        "validation_selected_C": selected.C,
        "best_validation_accuracy": max(entry[0] for entry in choices),
        "classifier_grid_seconds": classifier_seconds,
        "all_classifier_fits_converged": all(convergence),
    }


def run_curation(
    output: Path, seeds: int = 5, device: str = "cpu", threads: int = 4, gpu_backend: str = "native"
) -> None:
    import faiss

    output = output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Keep curation artifacts inside the project")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "runs.jsonl").exists():
        raise FileExistsError("Choose a new curation output directory")
    datasets = [
        d
        for d in image_datasets()
        if d.name in ["cifar10_resnet18", "cifar10_resnet18_longtail_balanced_test"]
    ]
    config = {
        "seeds": list(range(seeds)),
        "device": device,
        "gpu_backend": gpu_backend if device == "cuda" else None,
        "threads": threads,
        "fractions": [0.1, 0.25],
        "lloyd_iterations": 25,
        "emeans_epochs": 5,
        "selection": "nearest final member per occupied cluster; random fill for empty clusters",
        "initialization": "paired random training rows; k equals subset budget",
        "labels": "unused during clustering/selection; used for downstream supervised linear probe",
        "classifier": "LogisticRegression on frozen L2-normalized ResNet18 embeddings",
        "regularization": "C in [0.1,1,10], selected on validation accuracy; smaller C breaks ties",
        "test": "untouched balanced CIFAR10 split; no end-to-end image-model retraining",
        "controls": ["uniform random subset at identical budget", "all training images"],
        "timing": "selection includes initialization, transfers, clustering, representatives; "
        "pipeline also includes classifier grid fits. Cached embedding extraction excluded.",
    }
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    capture_sources(output)
    (output / "environment.json").write_text(json.dumps(environment(), indent=2), encoding="utf-8")
    fitter = fit
    if device == "cuda":
        from .gpu import fit_gpu, gpu_configuration, warmup_gpu

        (output / "gpu.json").write_text(
            json.dumps(gpu_configuration(gpu_backend), indent=2), encoding="utf-8"
        )
        warmup_gpu(gpu_backend)
        fitter = partial(fit_gpu, backend=gpu_backend)
    faiss.omp_set_num_threads(threads)
    rows = []
    selections_dir = output / "selected_indices"
    selections_dir.mkdir(exist_ok=True)
    with (
        threadpool_limits(limits=threads),
        (output / "runs.jsonl").open("w", encoding="utf-8", buffering=1) as stream,
    ):
        for dataset in datasets:
            full = {
                "dataset": dataset.name,
                "method": "full",
                "seed": -1,
                "fraction": 1.0,
                "subset_size": len(dataset.train),
                "selection_seconds": 0,
                **linear_probe(dataset, np.arange(len(dataset.train))),
            }
            full["pipeline_seconds"] = full["classifier_grid_seconds"]
            stream.write(json.dumps(full) + "\n")
            rows.append(full)
            for fraction in config["fractions"]:
                budget = max(10, round(len(dataset.train) * fraction))
                problem = replace(dataset, k=budget)
                for seed in config["seeds"]:
                    start = time.perf_counter()
                    init_ids = np.random.default_rng(seed).choice(
                        len(dataset.train), budget, replace=False
                    )
                    init = dataset.train[init_ids].copy()
                    initialization_seconds = time.perf_counter() - start
                    init_hash = hashlib.sha256(init.tobytes()).hexdigest()
                    methods = ["random", "lloyd", "emeans"]
                    np.random.default_rng(seed).shuffle(methods)
                    # Resolve any kernel compilation before timing either selector.
                    if device == "cuda" and seed == config["seeds"][0]:
                        for method, epochs in [("lloyd", 25), ("emeans", 5)]:
                            fitter(problem, init, seed, method, epochs)
                    for method in methods:
                        start = time.perf_counter()
                        stats = {}
                        if method == "random":
                            indices = np.random.default_rng(seed + 10000).choice(
                                len(dataset.train), budget, replace=False
                            )
                        else:
                            centers, stats = fitter(
                                problem, init, seed, method, 25 if method == "lloyd" else 5
                            )
                            indices = representative_indices(dataset.train, centers, budget, seed)
                        selection_seconds = time.perf_counter() - start
                        if method != "random":
                            selection_seconds += initialization_seconds
                        quality = linear_probe(dataset, indices)
                        record = serializable(
                            {
                                "dataset": dataset.name,
                                "method": method,
                                "device": device,
                                "seed": seed,
                                "fraction": fraction,
                                "subset_size": budget,
                                "initial_centroids_sha256": init_hash
                                if method != "random"
                                else None,
                                "selection_seconds": selection_seconds,
                                "pipeline_seconds": selection_seconds
                                + quality["classifier_grid_seconds"],
                                **quality,
                                "clustering_stats": stats,
                            }
                        )
                        np.save(
                            selections_dir / f"{dataset.name}_{fraction}_{seed}_{method}.npy",
                            indices,
                        )
                        stream.write(json.dumps(record, allow_nan=False) + "\n")
                        rows.append(record)
                    print(f"Curation: {dataset.name}, {fraction:.0%}, seed={seed}", flush=True)
    _write_csv(output / "runs.csv", rows)
    summarize_curation(output, rows)


def summarize_curation(output: Path, rows: list[dict]) -> None:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["fraction"], row["method"])].append(row)
    lines = [
        "# Image dataset curation: downstream evidence",
        "",
        "Select 10% or 25% of CIFAR-10 training images by clustering cached, frozen "
        "ResNet-18 embeddings. Train the same supervised linear classifier on selected "
        "images; choose C on validation accuracy; evaluate on an independent balanced "
        "test split. Labels never influence the clustering or representative selection.",
        "",
        "The long-tailed condition has a fixed 100:1 training class ratio. Its balanced "
        "test split measures coverage beyond the head-class training prior. Uniform "
        "random subsets and all available training images are controls.",
        "",
        "| Dataset | Kept | Method | Accuracy | Balanced accuracy | Rare recall | "
        "Selection seconds | Pipeline seconds |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    summaries = []
    for (name, fraction, method), records in sorted(groups.items()):
        fields = [
            "test_accuracy",
            "test_balanced_accuracy",
            "test_rare_recall",
            "selection_seconds",
            "pipeline_seconds",
        ]
        summary = {"dataset": name, "fraction": fraction, "method": method, "n": len(records)}
        for field in fields:
            summary[field] = bootstrap_median([r[field] for r in records if r[field] is not None])
        summaries.append(summary)
        medians = [summary[f]["median"] for f in fields]
        formatted = [f"{m:.3f}" if m is not None else "n/a" for m in medians]
        lines.append(f"| {name} | {fraction:.0%} | {method} | " + " | ".join(formatted) + " |")
    paired = []
    for name, fraction in sorted(
        {(r["dataset"], r["fraction"]) for r in rows if r["method"] != "full"}
    ):
        comparisons = {}
        for method in ["lloyd", "random"]:
            differences, selection_speedups = [], []
            for e in groups[(name, fraction, "emeans")]:
                other = next(r for r in groups[(name, fraction, method)] if r["seed"] == e["seed"])
                differences.append(e["test_accuracy"] - other["test_accuracy"])
                selection_speedups.append(other["selection_seconds"] / e["selection_seconds"])
            comparisons[method] = {
                "accuracy_delta": bootstrap_median(differences),
                "selection_speedup": bootstrap_median(selection_speedups),
            }
        paired.append({"dataset": name, "fraction": fraction, "emeans_vs": comparisons})
    (output / "summary.json").write_text(
        json.dumps({"groups": summaries, "paired": paired}, indent=2), encoding="utf-8"
    )
    lines += [
        "",
        "These are frozen-feature linear-probe results on a modest sample, not "
        "evidence that training a new vision model on a large curated corpus will have "
        "the same outcome. Embedding extraction is a common one-time cost excluded "
        "from the cached-embedding pipeline timings. See summary.json for paired "
        "bootstrap intervals and runs.jsonl for per-class counts, recall and convergence. "
        "Small selection timings are noisy. No improvement is assumed in advance.",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

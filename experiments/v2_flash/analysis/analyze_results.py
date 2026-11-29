"""Audit and summarize the frozen v2 campaign without changing its measurements.

Run with the existing project-local uv plotting environment:
    .venv/Scripts/python.exe experiments/v2_flash/analysis/analyze_results.py
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
RESULTS = STUDY / "results" / "comparison"
DATA = ROOT / "data" / "v2" / "stanford_online_products"
PLAN = json.loads((RESULTS / "run_manifest.json").read_text())["plan"]
PRECISIONS = PLAN["precisions_in_order"]
WORKLOADS = PLAN["workloads"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def estimate(values, median=False):
    """Exact enumeration of the ordinary bootstrap over five optimizer seeds."""
    x = np.asarray(values, dtype=np.float64)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Missing/nonfinite paired data")
    reduce = np.median if median else np.mean
    draws = np.array(list(itertools.product(range(len(x)), repeat=len(x))))
    interval = np.quantile(reduce(x[draws], axis=1), [0.025, 0.975])
    return {
        "value": float(reduce(x)),
        "ci95_seed_bootstrap": interval.tolist(),
        "seed_values": x.tolist(),
        "estimator": "median" if median else "mean",
    }


def name(record):
    return (
        f"{record['workload']}_k{record['k']}_s{record['seed']}_"
        f"{record['method']}_b{str(record['budget']).replace('.', 'p')}"
    )


def audit(fits, retrieval):
    manifest = read(RESULTS / "run_manifest.json")
    expected = set()
    for precision, workload, k, seed in itertools.product(
        PRECISIONS, WORKLOADS, PLAN["clusters"], PLAN["seeds"]
    ):
        for algorithm, budgets in [
            ("flash", PLAN["flash_iterations"]),
            ("emeans", PLAN["emeans_epochs"]),
        ]:
            for budget in budgets:
                expected.add(
                    name(
                        dict(
                            precision=precision,
                            workload=workload,
                            k=k,
                            seed=seed,
                            method=algorithm + "_" + precision,
                            budget=budget,
                        )
                    )
                )
    for workload, k, seed in itertools.product(WORKLOADS, PLAN["clusters"], PLAN["seeds"]):
        expected.add(
            name(
                dict(workload=workload, k=k, seed=seed, method="emeans_bf16_no_revival", budget=5.0)
            )
        )
    if expected != set(fits) or len(fits) != 1220:
        raise ValueError("Fit inventory does not match the frozen plan")
    for key, record in fits.items():
        if record["status"] != "complete" or record["seconds"] <= 0:
            raise ValueError("Incomplete fit: " + key)
        if sha(RESULTS / "centroids" / (key + ".npy")) != record["centroids_sha256"]:
            raise ValueError("Centroid checksum mismatch: " + key)
        if not np.isfinite(np.load(RESULTS / "centroids" / (key + ".npy"))).all():
            raise ValueError("Nonfinite saved centroids: " + key)
        if record["triton_f32_default"] != "ieee" or record["torch_tf32"]:
            raise ValueError("Unexpected precision setting")
    # The campaign source snapshot is immutable; live README/publication helpers can
    # gain later addenda without changing the code that produced the measurements.
    with zipfile.ZipFile(RESULTS / "source_snapshot.zip") as snapshot:
        sources_ok = all(
            hashlib.sha256(snapshot.read(filename)).hexdigest() == digest
            for filename, digest in manifest["source_files"].items()
        )
    working_copy_differences = [
        filename
        for filename, digest in manifest["source_files"].items()
        if not (STUDY / filename).exists() or sha(STUDY / filename) != digest
    ]
    meta = read(DATA / "features_metadata.json")
    feature_ok = sha(DATA / "resnet18_features.npy") == meta["features_sha256"]
    splits_ok = sha(DATA / "splits.npz") == meta["splits_sha256"]
    receipt_ok = sha(DATA / "dataset_ready.json") == manifest["dataset_receipt_sha256"]
    if not all([sources_ok, feature_ok, splits_ok, receipt_ok]):
        raise ValueError("Source/data integrity mismatch")
    initial = defaultdict(set)
    for record in fits.values():
        initial[(record["workload"], record["k"], record["seed"])].add(
            record["initial_centroids_float32_sha256"]
        )
    if any(len(values) != 1 for values in initial.values()):
        raise ValueError("Unequal paired starting centers")
    padded_search_results = []
    for key, record in retrieval.items():
        if record["status"] != "complete" or record["index_retrained"]:
            raise ValueError("Invalid retrieval evaluation: " + key)
        if sorted(row["nprobe"] for row in record["search"]) != PLAN["nprobe"]:
            raise ValueError("Missing query sweep")
        for row in record["search"]:
            missing = row["returned_candidate_slots_missing"]
            if missing < 0 or missing > record["query_count"] * 10:
                raise ValueError("Invalid missing-candidate count")
            if missing:
                # IVF legitimately pads with -1 when probed lists contain fewer than k rows.
                # The measured scorer explicitly masks these; retain them as a diagnostic.
                padded_search_results.append(
                    {"job": key, "nprobe": row["nprobe"], "missing_slots": missing}
                )
    status = read(RESULTS / "status.json")
    if status["status"] != "complete" or len(retrieval) != 140:
        raise ValueError("Campaign did not complete all evaluations")
    return {
        "status": "passed",
        "fit_files": len(fits),
        "centroid_hashes_verified": len(fits),
        "retrieval_indexes": len(retrieval),
        "retrieval_settings": len(retrieval) * 4,
        "source_hashes_verified": len(manifest["source_files"]),
        "source_verification_target": "immutable campaign source_snapshot.zip",
        "working_copy_differences_from_campaign": working_copy_differences,
        "feature_split_and_receipt_hashes_verified": True,
        "shared_starts_across_algorithms_precisions_and_budgets": True,
        "padded_search_results": padded_search_results,
        "heartbeat_warning": (RESULTS / "worker.stderr.log").read_text(encoding="utf-8").strip(),
        "heartbeat_warning_effect": (
            "Progress heartbeat thread stopped; "
            "controller completed all fits, indexes and summaries."
        ),
        "elapsed_minutes": status["elapsed_seconds"] / 60,
        "started_utc": status["started_utc"],
        "finished_utc": status["finished_utc"],
    }


def calculate(fits, retrieval):
    index = {
        (r["workload"], r["k"], r["seed"], r["method"], float(r["budget"])): r
        for r in fits.values()
    }

    def get(w, k, seed, method, budget):
        return index[w, k, seed, method, float(budget)]

    pairs, paper_pairs = [], []
    groups, quality_groups, equal_pass_groups, precision_groups, revival_groups = [], [], [], [], []
    selected_keys = set()
    for precision, workload, k in itertools.product(PRECISIONS, WORKLOADS, PLAN["clusters"]):
        group = []
        for seed in PLAN["seeds"]:
            flash = get(workload, k, seed, "flash_" + precision, 25)
            candidates = [
                get(workload, k, seed, "emeans_" + precision, budget)
                for budget in PLAN["emeans_epochs"]
            ]
            cross = next(
                (r for r in candidates if r["validation"]["mse"] <= flash["validation"]["mse"]),
                None,
            )
            if cross is None:
                raise ValueError(
                    "Unexpected uncrossed target; update this dataset-specific analysis"
                )
            selected_keys.update([name(flash), name(cross)])
            row = {
                "precision": precision,
                "workload": workload,
                "k": k,
                "seed": seed,
                "flash_job": name(flash),
                "emeans_job": name(cross),
                "epochs": cross["budget"],
                "speedup": flash["seconds"] / cross["seconds"],
                "flash_ms": flash["seconds"] * 1000,
                "emeans_ms": cross["seconds"] * 1000,
                "flash_validation_mse": flash["validation"]["mse"],
                "emeans_validation_mse": cross["validation"]["mse"],
                "assigned_rows_ratio": cross["assigned_rows"] / flash["assigned_rows"],
                "flash_peak_mib": max(p["total_bytes"] for p in flash["gpu_peak_memory"]) / 2**20,
                "emeans_peak_mib": max(p["total_bytes"] for p in cross["gpu_peak_memory"]) / 2**20,
            }
            pairs.append(row)
            group.append(row)
        groups.append(
            {
                "precision": precision,
                "workload": workload,
                "k": k,
                "epochs": estimate([r["epochs"] for r in group], median=True),
                "speedup": estimate([r["speedup"] for r in group], median=True),
                "flash_ms": estimate([r["flash_ms"] for r in group], median=True),
                "emeans_ms": estimate([r["emeans_ms"] for r in group], median=True),
                "emeans_faster_seeds": sum(r["speedup"] > 1 for r in group),
                "median_training_row_ratio": float(
                    np.median([r["assigned_rows_ratio"] for r in group])
                ),
                "median_flash_peak_mib": float(np.median([r["flash_peak_mib"] for r in group])),
                "median_emeans_peak_mib": float(np.median([r["emeans_peak_mib"] for r in group])),
            }
        )
        for budget in [3, 5, 10]:
            changes = []
            wins = 0
            for seed in PLAN["seeds"]:
                flash = get(workload, k, seed, "flash_" + precision, 25)
                em = get(workload, k, seed, "emeans_" + precision, budget)
                changes.append(100 * (em["validation"]["mse"] / flash["validation"]["mse"] - 1))
                wins += em["validation"]["mse"] < flash["validation"]["mse"]
            quality_groups.append(
                {
                    "precision": precision,
                    "workload": workload,
                    "k": k,
                    "emeans_epochs": budget,
                    "validation_mse_change_percent": estimate(changes),
                    "emeans_lower_loss_seeds": wins,
                }
            )
        for budget in [1, 2, 3, 5, 10]:
            changes, speedups = [], []
            for seed in PLAN["seeds"]:
                flash = get(workload, k, seed, "flash_" + precision, budget)
                em = get(workload, k, seed, "emeans_" + precision, budget)
                changes.append(100 * (em["validation"]["mse"] / flash["validation"]["mse"] - 1))
                speedups.append(flash["seconds"] / em["seconds"])
            equal_pass_groups.append(
                {
                    "precision": precision,
                    "workload": workload,
                    "k": k,
                    "passes": budget,
                    "validation_mse_change_percent": estimate(changes),
                    "speedup": estimate(speedups, median=True),
                    "flash_faster_seeds": sum(x < 1 for x in speedups),
                }
            )
    for workload, k in itertools.product(WORKLOADS, PLAN["clusters"]):
        group = []
        for seed in PLAN["seeds"]:
            flash = get(workload, k, seed, "flash_fp16", 25)
            em = next(
                get(workload, k, seed, "emeans_bf16", b)
                for b in PLAN["emeans_epochs"]
                if get(workload, k, seed, "emeans_bf16", b)["validation"]["mse"]
                <= flash["validation"]["mse"]
            )
            group.append(
                {"seed": seed, "epochs": em["budget"], "speedup": flash["seconds"] / em["seconds"]}
            )
        paper_pairs.append(
            {
                "workload": workload,
                "k": k,
                "epochs": estimate([r["epochs"] for r in group], median=True),
                "speedup": estimate([r["speedup"] for r in group], median=True),
                "seeds": group,
            }
        )
        for algorithm, budget in [("flash", 25), ("emeans", 5)]:
            reference = [get(workload, k, s, algorithm + "_fp16", budget) for s in PLAN["seeds"]]
            for precision in PRECISIONS:
                target = [
                    get(workload, k, s, algorithm + "_" + precision, budget) for s in PLAN["seeds"]
                ]
                precision_groups.append(
                    {
                        "workload": workload,
                        "k": k,
                        "algorithm": algorithm,
                        "precision": precision,
                        "budget": budget,
                        "fit_ms": estimate([r["seconds"] * 1000 for r in target], median=True),
                        "validation_mse": estimate([r["validation"]["mse"] for r in target]),
                        "mse_change_vs_fp16_percent": estimate(
                            [
                                100 * (a["validation"]["mse"] / b["validation"]["mse"] - 1)
                                for a, b in zip(target, reference, strict=True)
                            ]
                        ),
                        "time_ratio_vs_fp16": estimate(
                            [
                                a["seconds"] / b["seconds"]
                                for a, b in zip(target, reference, strict=True)
                            ],
                            median=True,
                        ),
                    }
                )
        changes, rare_changes, splits = [], [], []
        for seed in PLAN["seeds"]:
            default = get(workload, k, seed, "emeans_bf16", 5)
            no_revival = get(workload, k, seed, "emeans_bf16_no_revival", 5)
            selected_keys.add(name(no_revival))
            changes.append(
                100 * (no_revival["validation"]["mse"] / default["validation"]["mse"] - 1)
            )
            rare_key = str(PLAN["rare_superclass"])
            rare_changes.append(
                100
                * (
                    no_revival["natural_distribution_validation"]["per_supercategory_mse"][rare_key]
                    / default["natural_distribution_validation"]["per_supercategory_mse"][rare_key]
                    - 1
                )
            )
            splits.append(default["cluster_revivals"])
        revival_groups.append(
            {
                "workload": workload,
                "k": k,
                "no_revival_vs_default_mse_percent": estimate(changes),
                "no_revival_vs_default_rare_category_mse_percent": estimate(rare_changes),
                "default_cluster_revival_counts": splits,
            }
        )
    if selected_keys != set(retrieval):
        raise ValueError("Retrieval index inventory differs from independent selection")
    existing = read(RESULTS / "summary.json")
    for a, b in zip(pairs, existing["matched_precision_pairs"], strict=True):
        if (
            a["emeans_job"] != b["selected_emeans_job"]
            or abs(a["speedup"] - b["speedup_at_validation_target"]) > 1e-10
        ):
            raise ValueError("Independently recomputed crossing disagrees")
    search_pairs = []
    metrics = [
        "product_recall_at_1",
        "product_recall_at_10",
        "ann_recall_at_10",
        "rare_product_recall_at_10",
        "underrepresented_category_product_recall_at_10",
        "macro_supercategory_product_recall_at_10",
    ]
    for pair in pairs:
        f = retrieval[pair["flash_job"]]
        e = retrieval[pair["emeans_job"]]
        for fs, es in zip(f["search"], e["search"], strict=True):
            row = {
                key: pair[key]
                for key in ["precision", "workload", "k", "seed", "flash_job", "emeans_job"]
            }
            row.update(
                nprobe=fs["nprobe"],
                flash_batch_seconds=fs["batch_search_seconds"],
                emeans_batch_seconds=es["batch_search_seconds"],
                query_speedup=fs["batch_search_seconds"] / es["batch_search_seconds"],
                index_build_speedup=f["index_build_seconds"] / e["index_build_seconds"],
                fit_plus_index_build_speedup=f["fit_plus_index_build_seconds"]
                / e["fit_plus_index_build_seconds"],
                flash_gallery_fraction=fs["gallery_fraction_scanned"],
                emeans_gallery_fraction=es["gallery_fraction_scanned"],
            )
            for metric in metrics:
                row["flash_" + metric] = fs[metric]
                row["emeans_" + metric] = es[metric]
                row[metric + "_delta_pp"] = 100 * (es[metric] - fs[metric])
            search_pairs.append(row)
    search_groups = []
    for precision, workload, k, nprobe in itertools.product(
        PRECISIONS, WORKLOADS, PLAN["clusters"], PLAN["nprobe"]
    ):
        group = [
            r
            for r in search_pairs
            if (r["precision"], r["workload"], r["k"], r["nprobe"])
            == (precision, workload, k, nprobe)
        ]
        row = dict(precision=precision, workload=workload, k=k, nprobe=nprobe)
        for metric in metrics:
            row[metric + "_delta_pp"] = estimate([r[metric + "_delta_pp"] for r in group])
            row["flash_" + metric] = float(np.mean([r["flash_" + metric] for r in group]))
            row["emeans_" + metric] = float(np.mean([r["emeans_" + metric] for r in group]))
        row.update(
            query_speedup=estimate([r["query_speedup"] for r in group], median=True),
            fit_plus_index_build_speedup=estimate(
                [r["fit_plus_index_build_speedup"] for r in group], median=True
            ),
            flash_product_recall_at_10_wins=sum(
                r["product_recall_at_10_delta_pp"] < -1e-10 for r in group
            ),
            emeans_product_recall_at_10_wins=sum(
                r["product_recall_at_10_delta_pp"] > 1e-10 for r in group
            ),
            median_flash_batch_seconds=float(np.median([r["flash_batch_seconds"] for r in group])),
            median_emeans_batch_seconds=float(
                np.median([r["emeans_batch_seconds"] for r in group])
            ),
        )
        search_groups.append(row)
    return dict(
        crossing_groups=groups,
        crossing_pairs=pairs,
        paper_precision_pairing=paper_pairs,
        fixed_budget_quality=quality_groups,
        equal_pass_comparisons=equal_pass_groups,
        precision_comparisons=precision_groups,
        revival_diagnostic=revival_groups,
        search_groups=search_groups,
        search_pairs=search_pairs,
    )


def export_csv(filename, rows):
    with (HERE / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    fits = {path.stem: read(path) for path in (RESULTS / "fits").glob("*.json")}
    retrieval = {path.stem: read(path) for path in (RESULTS / "retrieval").glob("*.json")}
    verification = audit(fits, retrieval)
    output = calculate(fits, retrieval)
    output["audit"] = verification
    output["exact_search_reference"] = read(RESULTS / "exact_search.json")
    write(HERE / "analysis.json", output)
    export_csv("paired_crossings.csv", output["crossing_pairs"])
    export_csv("paired_search.csv", output["search_pairs"])
    write(HERE / "audit.json", verification)
    brief = {
        "audit": {
            k: v
            for k, v in verification.items()
            if k not in {"heartbeat_warning", "padded_search_results"}
        },
        "crossings": [
            {
                k: row[k] if k in {"precision", "workload", "k"} else row[k]["value"]
                for k in [
                    "precision",
                    "workload",
                    "k",
                    "epochs",
                    "speedup",
                    "flash_ms",
                    "emeans_ms",
                ]
            }
            for row in output["crossing_groups"]
        ],
        "search_nprobe16": [
            {
                "precision": row["precision"],
                "workload": row["workload"],
                "k": row["k"],
                "product_r10_delta_pp": row["product_recall_at_10_delta_pp"]["value"],
                "rare_r10_delta_pp": row["rare_product_recall_at_10_delta_pp"]["value"],
                "rare_category_r10_delta_pp": row[
                    "underrepresented_category_product_recall_at_10_delta_pp"
                ]["value"],
                "query_speedup": row["query_speedup"]["value"],
                "index_build_plus_fit_speedup": row["fit_plus_index_build_speedup"]["value"],
            }
            for row in output["search_groups"]
            if row["nprobe"] == 16
        ],
        "revival": output["revival_diagnostic"],
    }
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()

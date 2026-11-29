"""Audit and describe completed V2.1 artifacts without changing the frozen run."""

# ruff: noqa: E402, E501, B023 -- local path bootstrap; loop helpers never escape their loop.

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY))
from common import OUT, PLAN, ROOT, job_name, jobs, load_split, read, sha, write
from datasets import validate
from search import choose, metrics, pair_name
from training import select_model

HERE = Path(__file__).resolve().parent


def median(values):
    return float(np.median(values)) if len(values) else None


def wins(values):
    values = np.array(values)
    return {
        "emeans": int((values > 1e-10).sum()),
        "flash": int((values < -1e-10).sum()),
        "ties": int((abs(values) <= 1e-10).sum()),
    }


def analyze():
    manifest = read(OUT / "run_manifest.json")
    audit = {
        "status": "passed",
        "mismatches": [],
        "fits": 0,
        "selected_pairs": 0,
        "retrieval_pairs": 0,
        "prediction_arrays_rechecked": 0,
        "latency_traces_rechecked": 0,
        "gallery_distance_counter_checks": 0,
    }

    def require(ok, message):
        if not ok:
            audit["mismatches"].append(message)

    for category in ["sources", "inputs"]:
        for relative, digest in manifest["identity"][category].items():
            require(sha(ROOT / relative) == digest, category + ": " + relative)
    for relative, digest in manifest["protected_hashes"].items():
        require(sha(ROOT / relative) == digest, "publication: " + relative)
    require(sha(OUT / "source_snapshot.zip") == manifest["source_snapshot_sha256"], "snapshot")
    splits = {d: load_split(d) for d in PLAN["datasets"]}
    for dataset, split in splits.items():
        validate(split, dataset == "sop")
    inventory = {}
    for spec in jobs("full"):
        name = job_name(spec)
        row = read(OUT / "fits" / (name + ".json"))
        require(row["status"] == "complete", name + " incomplete")
        require(all(row[k] == v for k, v in spec.items()), name + " spec")
        require(
            sha(OUT / "centroids" / (name + ".npy")) == row["centroids_sha256"], name + " centroid"
        )
        require(row["triton_f32_default"] == "ieee" and not row["torch_tf32"], name + " precision")
        inventory[name] = row
    audit["fits"] = len(inventory)
    selected = read(OUT / "selection.json")
    held = read(OUT / "clustering_test.json")
    require(held["selection_sha256"] == sha(OUT / "selection.json"), "test selection digest")
    require(not selected["clustering_test_used_for_selection"], "test leaked to selection")
    require(not selected["retrieval_outcomes_used_for_selection"], "retrieval leaked to selection")
    groups, raw_search, failure_rows = defaultdict(list), [], []
    for pair in held["pairs"]:
        name = pair_name(pair)
        key = tuple(pair[k] for k in ["dataset", "encoder", "precision", "k"])
        stem = pair["baseline"].rsplit("_flash_b", 1)[0]
        baseline = inventory[pair["baseline"]]
        candidates = [inventory[f"{stem}_emeans_b{b}"] for b in PLAN["emeans_epochs"]]
        chosen, crossed = select_model(baseline, candidates)
        require(
            job_name(chosen) == pair["emeans"] and crossed == pair["crossed_validation_target"],
            name + " selection",
        )
        paired_fits = candidates + [
            inventory[f"{stem}_flash_b{b}"] for b in PLAN["flash_iterations"]
        ]
        require(
            len({r["initial_centroids_float32_sha256"] for r in paired_fits}) == 1, name + " init"
        )
        require(
            len({tuple(r["initial_source_rows"]) for r in paired_fits}) == 1, name + " init rows"
        )
        search = read(OUT / "retrieval" / (name + ".json"))
        path = OUT / "retrieval" / (name + ".npz")
        require(sha(path) == search["prediction_sha256"], name + " predictions")
        require(
            search["pair"] == next(p for p in selected["pairs"] if pair_name(p) == name),
            name + " retrieval selection",
        )
        split = splits[pair["dataset"]]
        gallery_labels = split["labels"][split["gallery"]]
        with (
            np.load(
                OUT / "retrieval" / f"reference_{pair['dataset']}_{pair['encoder']}.npz"
            ) as ref,
            np.load(path) as saved,
        ):
            checked = set()

            def check_prediction(prefix, subset, expected):
                if prefix in checked:
                    return
                observed, arrays = metrics(
                    saved[prefix + "_ids"],
                    ref[subset],
                    split["labels"][split[subset]],
                    gallery_labels,
                    split["categories"][split[subset]],
                )
                require(observed == expected, name + " metrics " + prefix)
                for field, values in arrays.items():
                    require(
                        np.array_equal(saved[prefix + "_" + field], values),
                        name + " saved " + prefix + field,
                    )
                checked.add(prefix)
                audit["prediction_arrays_rechecked"] += 1

            def check_latency(prefix, expected):
                trace = saved[prefix + "_latency_ms"]
                for q, metric in [(0.5, "p50_ms"), (0.95, "p95_ms"), (0.99, "p99_ms")]:
                    require(
                        abs(float(np.quantile(trace, q)) - expected[metric]) < 1e-12,
                        name + " " + prefix + metric,
                    )
                audit["latency_traces_rechecked"] += 1

            for subset in ["calibration", "evaluation", "gallery"]:
                require(
                    np.array_equal(saved[subset + "_source_rows"], split[subset]),
                    name + " source rows " + subset,
                )
            for method in ["flash", "emeans"]:
                for profile in search["calibration"][method]:
                    prefix = f"{method}_cal_np{profile['nprobe']}"
                    check_prediction(prefix, "calibration", profile["metrics"])
                    check_latency(prefix, profile["latency"])
            for fraction, values in search["candidate_budgets"].items():
                for method in ["flash", "emeans"]:
                    row = values[method]
                    check_prediction(row["prediction_prefix"], "evaluation", row["metrics"])
                    expected = len(split["evaluation"]) * values["exact_gallery_budget"]
                    require(
                        all(c == expected for c in row["timing"]["gallery_distance_counts"]),
                        name + " actual budget",
                    )
                    require(row["timing"]["candidate_cap_verified"], name + " native cap flag")
                    audit["gallery_distance_counter_checks"] += len(
                        row["timing"]["gallery_distance_counts"]
                    )
                raw_search.append(
                    {
                        "cell": list(key),
                        "seed": pair["seed"],
                        "mode": "candidate",
                        "budget": fraction,
                        "flash": values["flash"]["metrics"]["target_recall_at_10"],
                        "emeans": values["emeans"]["metrics"]["target_recall_at_10"],
                        "eligible": True,
                    }
                )
            for limit, values in search["latency_ceilings"].items():
                for method in ["flash", "emeans"]:
                    choice = choose(search["calibration"][method], float(limit))
                    require(
                        choice == search["calibration_choices"][limit][method],
                        name + " calibration choice",
                    )
                    row = values[method]
                    if row["calibration_feasible"]:
                        require(row["nprobe"] == choice["nprobe"], name + " test nprobe")
                        check_prediction(row["prediction_prefix"], "evaluation", row["metrics"])
                        check_latency(row["prediction_prefix"], row["latency"])
                        require(
                            row["test_deadline_met"] == (row["latency"]["p95_ms"] <= float(limit)),
                            name + " deadline",
                        )
                    if not row["test_deadline_met"]:
                        failure_rows.append(
                            {
                                "pair": name,
                                "limit_ms": float(limit),
                                "method": method,
                                "calibration_feasible": row["calibration_feasible"],
                                "test_p95_ms": row.get("latency", {}).get("p95_ms"),
                            }
                        )
                raw_search.append(
                    {
                        "cell": list(key),
                        "seed": pair["seed"],
                        "mode": "latency",
                        "budget": limit,
                        "flash": values["flash"].get("metrics", {}).get("target_recall_at_10"),
                        "emeans": values["emeans"].get("metrics", {}).get("target_recall_at_10"),
                        "eligible": values["both_test_deadlines_met"],
                    }
                )
        e5, f5 = inventory[stem + "_emeans_b5"], inventory[stem + "_flash_b5"]
        build = search["index_build_seconds"]
        groups[key].append(
            {
                **pair,
                "flash_ms": baseline["seconds"] * 1000,
                "emeans_ms": chosen["seconds"] * 1000,
                "fixed5_flash_over_emeans_time": f5["seconds"] / e5["seconds"],
                "fixed5_validation_mse_ratio": e5["validation"]["mse"] / f5["validation"]["mse"],
                "fixed5_vs_flash25_validation_mse_ratio": e5["validation"]["mse"]
                / baseline["validation"]["mse"],
                "flash_build_ms": build["flash"] * 1000,
                "emeans_build_ms": build["emeans"] * 1000,
                "fit_upload_build_speedup": (baseline["fit_plus_upload_seconds"] + build["flash"])
                / (chosen["fit_plus_upload_seconds"] + build["emeans"]),
                "flash_peak_mib": max(r["total_bytes"] for r in baseline["gpu_peak_memory"])
                / 2**20,
                "emeans_peak_mib": max(r["total_bytes"] for r in chosen["gpu_peak_memory"]) / 2**20,
            }
        )
        audit["retrieval_pairs"] += 1
    audit["selected_pairs"] = len(held["pairs"])
    require(
        len(groups) == 24
        and audit["fits"] == 840
        and audit["selected_pairs"] == 120
        and audit["retrieval_pairs"] == 120,
        "inventory counts",
    )
    if audit["mismatches"]:
        audit["status"] = "failed"
    write(HERE / "audit.json", audit)
    if audit["mismatches"]:
        raise ValueError(audit["mismatches"])
    training = []
    for key, values in sorted(groups.items()):
        crossed = [v for v in values if v["crossed_validation_target"]]
        training.append(
            {
                "cell": list(key),
                "count": len(values),
                "crossed": len(crossed),
                "crossed_and_faster": sum(v["speedup_at_validation_target"] > 1 for v in crossed),
                "epoch_counts": dict(Counter(v["emeans_epochs"] for v in values)),
                **{
                    field + "_median": median([v[field] for v in values])
                    for field in [
                        "flash_ms",
                        "emeans_ms",
                        "test_mse_ratio",
                        "fixed5_flash_over_emeans_time",
                        "fixed5_validation_mse_ratio",
                        "fixed5_vs_flash25_validation_mse_ratio",
                        "flash_build_ms",
                        "emeans_build_ms",
                        "fit_upload_build_speedup",
                        "flash_peak_mib",
                        "emeans_peak_mib",
                    ]
                },
                "target_speedup_median": median(
                    [v["speedup_at_validation_target"] for v in crossed]
                ),
                "test_mse_emeans_wins": sum(v["test_mse_ratio"] < 1 for v in values),
            }
        )
    retrieval = []
    cells = defaultdict(list)
    for row in raw_search:
        cells[tuple(row["cell"]) + (row["mode"], row["budget"])].append(row)
    for key, values in sorted(cells.items()):
        eligible = [v for v in values if v["eligible"]]
        differences = [(v["emeans"] - v["flash"]) * 100 for v in eligible]
        retrieval.append(
            {
                "cell": list(key[:4]),
                "mode": key[4],
                "budget": key[5],
                "eligible": len(eligible),
                "flash_recall10_median": median([v["flash"] * 100 for v in eligible]),
                "emeans_recall10_median": median([v["emeans"] * 100 for v in eligible]),
                "paired_difference_pp_median": median(differences),
                "seed_wins": wins(differences),
            }
        )
    # A direct exact-search feature comparison, independent of either clustering algorithm.
    encoders = []
    for dataset, split in splits.items():
        for encoder in PLAN["encoders"]:
            with np.load(OUT / "retrieval" / f"reference_{dataset}_{encoder}.npz") as ref:
                result, _ = metrics(
                    ref["evaluation"],
                    ref["evaluation"],
                    split["labels"][split["evaluation"]],
                    split["labels"][split["gallery"]],
                    split["categories"][split["evaluation"]],
                )
            encoders.append({"dataset": dataset, "encoder": encoder, "exact_retrieval": result})
    paper_like = []
    for dataset, settings in PLAN["datasets"].items():
        for encoder in PLAN["encoders"]:
            for k in settings["clusters"]:
                speeds, epochs = [], []
                for seed in PLAN["optimizer_seeds"]:
                    fst = f"{dataset}_{encoder}_fp16_k{k}_s{seed}"
                    est = f"{dataset}_{encoder}_bf16_k{k}_s{seed}"
                    candidate, crossed = select_model(
                        inventory[fst + "_flash_b25"],
                        [inventory[est + f"_emeans_b{b}"] for b in PLAN["emeans_epochs"]],
                    )
                    if crossed:
                        speeds.append(
                            inventory[fst + "_flash_b25"]["seconds"] / candidate["seconds"]
                        )
                        epochs.append(candidate["budget"])
                paper_like.append(
                    {
                        "dataset": dataset,
                        "encoder": encoder,
                        "k": k,
                        "crossed": len(speeds),
                        "speedup_median": median(speeds),
                        "epochs": epochs,
                    }
                )
    output = {
        "audit": audit,
        "training": training,
        "retrieval": retrieval,
        "encoders": encoders,
        "paper_like_bf16_emeans_vs_fp16_flash": paper_like,
        "deadline_failures": failure_rows,
        "uncrossed_pairs": [
            v for values in groups.values() for v in values if not v["crossed_validation_target"]
        ],
    }
    write(HERE / "findings.json", output)
    print(
        json.dumps(
            {
                "audit": audit,
                "training": training,
                "encoders": encoders,
                "paper_like": paper_like,
                "deadline_failures": failure_rows,
                "uncrossed": [
                    {
                        k: v[k]
                        for k in [
                            "dataset",
                            "encoder",
                            "precision",
                            "k",
                            "seed",
                            "validation_mse_ratio",
                            "test_mse_ratio",
                        ]
                    }
                    for v in output["uncrossed_pairs"]
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    analyze()

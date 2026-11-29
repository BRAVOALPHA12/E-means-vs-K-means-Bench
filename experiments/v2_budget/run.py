"""Detached/resumable V2.1 controller. Reads old evidence; writes only this study."""
# ruff: noqa: E501
# Long literals are generated report tables and protocol descriptions.

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import itertools
import json
import os
import platform
import sys
import threading
import time
import traceback
import zipfile
from collections import defaultdict

import faiss
import numpy as np
from budget_core import (
    DATA,
    OUT,
    PLAN,
    ROOT,
    SOURCE,
    STUDY,
    batch_search,
    choose_latency,
    latency_search,
    make_index,
    make_query_split,
    outcome,
    pair_name,
    params,
    preflight,
    publication_hashes,
    sha,
    utc,
    write_json,
    write_npz,
)

STATE = {}
STATE_LOCK = threading.RLock()


def status(**fields):
    with STATE_LOCK:
        STATE.update(fields)
        STATE.update(updated_utc=utc(), worker_pid=os.getpid())
        write_json(OUT / "status.json", STATE, critical=False)


def heartbeat(stop):
    while not stop.wait(10):
        status()


def prepare():
    if json.loads((SOURCE / "status.json").read_text())["status"] != "complete":
        raise RuntimeError("Original V2 campaign is incomplete")
    pairs = json.loads((SOURCE / "validation_crossings.json").read_text())
    if len(pairs) != 60 or not all(p["crossed"] for p in pairs):
        raise RuntimeError("Expected the 60 already-selected V2 pairs")
    metadata = json.loads((DATA / "features_metadata.json").read_text())
    inputs = {
        "features": sha(DATA / "resnet18_features.npy"),
        "old_splits": sha(DATA / "splits.npz"),
        "crossings": sha(SOURCE / "validation_crossings.json"),
        "source_manifest": sha(SOURCE / "run_manifest.json"),
        "dependency_lock": sha(ROOT / "experiments/v2_flash/uv.lock"),
    }
    if (
        inputs["features"] != metadata["features_sha256"]
        or inputs["old_splits"] != metadata["splits_sha256"]
    ):
        raise RuntimeError("Saved feature/split checksum mismatch")
    for pair in pairs:
        for field in ["baseline_job", "selected_emeans_job"]:
            job = pair[field]
            record = json.loads((SOURCE / "fits" / (job + ".json")).read_text())
            digest = sha(SOURCE / "centroids" / (job + ".npy"))
            if record["centroids_sha256"] != digest:
                raise RuntimeError("Original centroid mismatch: " + job)
            inputs[job] = {
                "centroid_sha256": digest,
                "fit_record_sha256": sha(SOURCE / "fits" / (job + ".json")),
            }
    source_files = {
        p.name: sha(p)
        for p in sorted(STUDY.iterdir())
        if p.suffix in {".py", ".json", ".md", ".ps1"}
    }
    manifest_path = OUT / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["inputs"] != inputs or manifest["source_files"] != source_files:
            raise RuntimeError("Source or inputs changed; choose a new output folder")
        if sha(OUT / "query_split.npz") != manifest["query_split_sha256"]:
            raise RuntimeError("New query split cache corrupted")
    else:
        split = make_query_split()
        write_npz(OUT / "query_split.npz", **split)
        with zipfile.ZipFile(OUT / "source_snapshot.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for filename in source_files:
                archive.write(STUDY / filename, filename)
        manifest = {
            "created_utc": utc(),
            "plan": PLAN,
            "source_files": source_files,
            "inputs": inputs,
            "query_split_sha256": sha(OUT / "query_split.npz"),
            "publication_hashes_before": publication_hashes(),
            "faiss": faiss.__version__,
            "numpy": np.__version__,
            "python": sys.version,
            "platform": platform.platform(),
            "uv_environment": "experiments/v2_flash/.venv",
            "faiss_distribution": importlib.metadata.version("faiss-cpu"),
            "original_v2_files_modified": False,
        }
        write_json(manifest_path, manifest)
    with np.load(OUT / "query_split.npz") as archive:
        split = {key: archive[key] for key in archive.files}
    features = np.load(DATA / "resnet18_features.npy", mmap_mode="r")
    arrays = {
        name: np.ascontiguousarray(features[split[name]], dtype=np.float32)
        for name in ["gallery", "calibration", "evaluation"]
    }
    return pairs, manifest, split, arrays


def reference(arrays, split):
    location = OUT / "exact_reference.npz"
    metadata = OUT / "exact_reference.json"
    if location.exists() and metadata.exists():
        record = json.loads(metadata.read_text())
        if sha(location) != record["predictions_sha256"]:
            raise RuntimeError("Exact reference checksum mismatch")
        with np.load(location) as archive:
            return {name: archive[name] for name in ["calibration", "evaluation"]}
    faiss.omp_set_num_threads(PLAN["batch_threads"])
    index = faiss.IndexFlatL2(arrays["gallery"].shape[1])
    index.add(arrays["gallery"])
    ids = {}
    for name in ["calibration", "evaluation"]:
        _, ids[name] = index.search(arrays[name], 10)
    timings = []
    for _ in range(PLAN["batch_repeats"]):
        started = time.perf_counter_ns()
        index.search(arrays["evaluation"], 10)
        timings.append((time.perf_counter_ns() - started) / 1e9)
    latency, times = latency_search(
        index, arrays["evaluation"], split["evaluation_latency"], None, PLAN["seed"]
    )
    metrics, _ = outcome(
        ids["evaluation"],
        ids["evaluation"],
        split["products"][split["evaluation"]],
        split["products"][split["gallery"]],
        split["categories"][split["evaluation"]],
    )
    write_npz(location, **ids, latency_ms=times)
    write_json(
        metadata,
        {
            "status": "complete",
            "metrics": metrics,
            "batch_seconds_calls": timings,
            "single_query_latency": latency,
            "predictions_sha256": sha(location),
            "gallery_images": len(arrays["gallery"]),
            "evaluation_queries": len(arrays["evaluation"]),
            "note": "Exact-neighbor reference, not a semantic-recall upper bound",
        },
    )
    return ids


def evaluate_pair(pair, split, arrays, exact, number):
    name = pair_name(pair)
    destination = OUT / "pairs" / (name + ".json")
    prediction_path = OUT / "predictions" / (name + ".npz")
    if destination.exists():
        record = json.loads(destination.read_text())
        if record["status"] != "complete" or sha(prediction_path) != record["prediction_sha256"]:
            raise RuntimeError("Invalid completed pair cache: " + name)
        return record
    saved, indexes, keep_quantizers = {}, {}, []
    result = {
        "status": "complete",
        "pair": pair,
        "index_retrained": False,
        "calibration": {"flash": [], "emeans": []},
        "candidates": {},
        "controls": {},
        "latency": {},
    }
    labels = ["flash", "emeans"]
    if pair["seed"] % 2:
        labels.reverse()
    for label in labels:
        job = pair["baseline_job" if label == "flash" else "selected_emeans_job"]
        centers = np.load(SOURCE / "centroids" / (job + ".npy"))
        faiss.omp_set_num_threads(PLAN["batch_threads"])
        index, quantizer = make_index(centers, arrays["gallery"])
        indexes[label] = index
        keep_quantizers.append(quantizer)
    gallery_products = split["products"][split["gallery"]]

    def predictions(prefix, ids, subset):
        metrics, values = outcome(
            ids,
            exact[subset],
            split["products"][split[subset]],
            gallery_products,
            split["categories"][split[subset]],
        )
        for key, value in values.items():
            saved[prefix + "_" + key] = value
        return metrics

    # All selection inputs come from calibration queries, never evaluation labels.
    for config_no, nprobe in enumerate(PLAN["nprobe_grid"]):
        status(
            phase="latency_calibration",
            active_pair=name,
            setting=f"nprobe={nprobe}",
            completed_pairs=number,
        )
        order = labels if config_no % 2 == 0 else labels[::-1]
        for label in order:
            parameters = params(nprobe)
            ids, _ = batch_search(indexes[label], arrays["calibration"], parameters, repeats=1)
            prefix = f"{label}_cal_np{nprobe}"
            metrics = predictions(prefix, ids, "calibration")
            latency, times = latency_search(
                indexes[label],
                arrays["calibration"],
                split["calibration_latency"],
                parameters,
                PLAN["seed"] + number * 100 + config_no,
            )
            saved[prefix + "_latency_ms"] = times
            result["calibration"][label].append(
                {
                    "nprobe": nprobe,
                    "metrics": metrics,
                    "latency": latency,
                    "prediction_prefix": prefix,
                }
            )
    selections = {
        str(ceiling): {
            label: choose_latency(result["calibration"][label], ceiling) for label in labels
        }
        for ceiling in PLAN["latency_ceilings_ms"]
    }
    result["calibration_choices"] = selections
    for budget_no, budget in enumerate(PLAN["candidate_budgets"]):
        status(
            phase="candidate_budget_evaluation", active_pair=name, setting=f"candidates={budget}"
        )
        row = {}
        order = labels if budget_no % 2 == 0 else labels[::-1]
        for label in order:
            ids, timing = batch_search(
                indexes[label],
                arrays["evaluation"],
                params(pair["k"], budget),
                repeats=PLAN["batch_repeats"],
            )
            prefix = f"{label}_candidates_{budget}"
            row[label] = {
                "metrics": predictions(prefix, ids, "evaluation"),
                "batch": timing,
                "prediction_prefix": prefix,
            }
        result["candidates"][str(budget)] = row
    selected_probes = {
        label: {row[label]["nprobe"] for row in selections.values() if row[label] is not None}
        for label in labels
    }
    native_results = {label: {} for label in labels}
    probes = sorted(set(PLAN["control_nprobe"]).union(*selected_probes.values()))
    for config_no, nprobe in enumerate(probes):
        status(phase="native_search_evaluation", active_pair=name, setting=f"nprobe={nprobe}")
        order = labels if config_no % 2 == 0 else labels[::-1]
        for label in order:
            if nprobe not in PLAN["control_nprobe"] and nprobe not in selected_probes[label]:
                continue
            parameters = params(nprobe)
            ids, batch = batch_search(
                indexes[label], arrays["evaluation"], parameters, repeats=PLAN["batch_repeats"]
            )
            prefix = f"{label}_test_np{nprobe}"
            row = {
                "metrics": predictions(prefix, ids, "evaluation"),
                "batch": batch,
                "prediction_prefix": prefix,
                "nprobe": nprobe,
            }
            if nprobe in selected_probes[label]:
                latency, times = latency_search(
                    indexes[label],
                    arrays["evaluation"],
                    split["evaluation_latency"],
                    parameters,
                    PLAN["seed"] + number * 100 + 50 + config_no,
                )
                saved[prefix + "_latency_ms"] = times
                row["latency"] = latency
            native_results[label][nprobe] = row
    for nprobe in PLAN["control_nprobe"]:
        result["controls"][str(nprobe)] = {label: native_results[label][nprobe] for label in labels}
    for ceiling in PLAN["latency_ceilings_ms"]:
        choices = selections[str(ceiling)]
        row = {}
        for label in labels:
            choice = choices[label]
            if choice is None:
                row[label] = {"calibration_feasible": False, "test_deadline_met": False}
            else:
                native = native_results[label][choice["nprobe"]]
                row[label] = {
                    **native,
                    "calibration_feasible": True,
                    "calibration_p95_ms": choice["latency"]["p95_ms"],
                    "test_deadline_met": native["latency"]["p95_ms"] <= ceiling,
                }
        row["both_test_deadlines_met"] = all(row[label]["test_deadline_met"] for label in labels)
        result["latency"][str(ceiling)] = row
    write_npz(prediction_path, **saved)
    result.update(prediction_sha256=sha(prediction_path), completed_utc=utc())
    write_json(destination, result)
    return result


def interval(values):
    if not values:
        return None
    x = np.asarray(values, dtype=float)
    indices = np.array(list(itertools.product(range(len(x)), repeat=len(x))))
    quantiles = np.quantile(x[indices].mean(1), [0.025, 0.975])
    return {
        "mean": float(x.mean()),
        "ci95_seed_bootstrap": quantiles.tolist(),
        "seed_values": x.tolist(),
    }


def summarize(records, manifest):
    import csv

    rows, groups, hits_cache = [], defaultdict(list), {}

    def hits(record, prefix):
        key = (pair_name(record["pair"]), prefix)
        if key not in hits_cache:
            with np.load(OUT / "predictions" / (key[0] + ".npz")) as archive:
                hits_cache[key] = archive[prefix + "_product_hit10"].astype(float)
        return hits_cache[key]

    for record in records:
        pair = record["pair"]
        for mode in ["candidates", "latency", "controls"]:
            for budget, settings in record[mode].items():
                f, e = settings["flash"], settings["emeans"]
                feasible = "metrics" in f and "metrics" in e
                row = {
                    "mode": mode,
                    "budget": float(budget),
                    "precision": pair["precision"],
                    "workload": pair["workload"],
                    "k": pair["k"],
                    "seed": pair["seed"],
                    "both_calibration_feasible": feasible,
                    "both_test_deadlines_met": settings.get("both_test_deadlines_met"),
                }
                if feasible:
                    row.update(
                        flash_product_recall_at_10=f["metrics"]["product_recall_at_10"],
                        emeans_product_recall_at_10=e["metrics"]["product_recall_at_10"],
                        product_recall_difference_pp=100
                        * (
                            e["metrics"]["product_recall_at_10"]
                            - f["metrics"]["product_recall_at_10"]
                        ),
                        ann_recall_difference_pp=100
                        * (e["metrics"]["ann_recall_at_10"] - f["metrics"]["ann_recall_at_10"]),
                        flash_mean_gallery_distances=f["batch"]["mean_gallery_distances"],
                        emeans_mean_gallery_distances=e["batch"]["mean_gallery_distances"],
                        flash_nprobe=f["batch"]["nprobe"],
                        emeans_nprobe=e["batch"]["nprobe"],
                        flash_p95_ms=f.get("latency", {}).get("p95_ms"),
                        emeans_p95_ms=e.get("latency", {}).get("p95_ms"),
                    )
                    per_query = hits(record, e["prediction_prefix"]) - hits(
                        record, f["prediction_prefix"]
                    )
                else:
                    per_query = None
                rows.append(row)
                groups[
                    (mode, float(budget), pair["precision"], pair["workload"], pair["k"])
                ].append((row, per_query))
    summary = []
    rng = np.random.default_rng(PLAN["seed"])
    for key, values in sorted(groups.items()):
        mode, budget, precision, workload, k = key
        feasible = [(row, delta) for row, delta in values if row["both_calibration_feasible"]]
        matched = [
            (row, delta)
            for row, delta in feasible
            if mode != "latency" or row["both_test_deadlines_met"]
        ]
        item = {
            "mode": mode,
            "budget": budget,
            "precision": precision,
            "workload": workload,
            "k": k,
            "total_seed_pairs": len(values),
            "feasible_pairs": len(feasible),
            "matched_test_pairs": len(matched),
            "all_feasible_product_delta_pp": interval(
                [r["product_recall_difference_pp"] for r, _ in feasible]
            ),
            "matched_product_delta_pp": interval(
                [r["product_recall_difference_pp"] for r, _ in matched]
            ),
            "flash_recall_wins": sum(
                r["product_recall_difference_pp"] < -1e-10 for r, _ in matched
            ),
            "emeans_recall_wins": sum(
                r["product_recall_difference_pp"] > 1e-10 for r, _ in matched
            ),
        }
        if matched:
            # A separate, conditional query bootstrap, not a combined uncertainty interval.
            averaged = np.mean([delta for _, delta in matched], axis=0)
            outcomes, counts = np.unique(averaged, return_counts=True)
            samples = rng.multinomial(len(averaged), counts / len(averaged), size=10000)
            qci = np.quantile((samples @ outcomes) * 100 / len(averaged), [0.025, 0.975])
            item["ci95_query_bootstrap_conditional_on_seeds"] = qci.tolist()
        summary.append(item)
    before = manifest["publication_hashes_before"]
    after = publication_hashes()
    untouched = all(after.get(path) == digest for path, digest in before.items())
    report_data = {
        "status": "complete",
        "groups": summary,
        "paired": rows,
        "publication_files_unchanged": untouched,
        "publication_file_hashes_after": after,
        "old_v2_results_modified": False,
        "new_calibration_queries": 500,
        "new_evaluation_queries": 3000,
        "gallery_images": 54002,
        "uncertainty": "Pointwise seed intervals and separate query intervals conditional on seeds; no multiple-comparison correction",
    }
    write_json(OUT / "summary.json", report_data)
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with (OUT / "paired_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# V2.1: matched search budgets on saved product-image embeddings",
        "",
        "Completed all 60 paired comparisons, reusing the original V2 selected centroids.",
        "",
        "No new dataset/model download or clustering fit was performed. Original V1/V2 results,",
        f"posts, README and publication bundles were left unchanged: **{untouched}**.",
        "",
        "This addendum uses 500 new calibration queries and 3,000 new evaluation queries, all",
        "from products never used as queries in V2. The shared shuffled gallery has 54,002 images.",
        "Therefore absolute recalls should not be compared directly with the old query split.",
        "",
        "## Equal candidate work",
        "",
        "Native FAISS caps were verified by distance counters. Routing all coarse lists is",
        "included in batch time, but the budget counts gallery distances only. Positive recall",
        "differences favor e-means; negative differences favor Flash. Intervals vary optimizer seeds.",
        "",
        "| Budget | Precision | Distribution | k | E minus F product recall, pp [95% CI] | E wins / F wins |",
        "|---|---|---|---:|---:|---:|",
    ]
    for item in summary:
        if item["mode"] == "candidates":
            value = item["matched_product_delta_pp"]
            lo, hi = value["ci95_seed_bootstrap"]
            lines.append(
                f"| {item['budget']:g} | {item['precision']} | {item['workload']} | {item['k']} | {value['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {item['emeans_recall_wins']} / {item['flash_recall_wins']} |"
            )
    lines += [
        "",
        "## Shared latency ceilings",
        "",
        "Each method chose nprobe using calibration product recall subject to a p95 headroom",
        "constraint. Test deadlines can still fail. The table shows the number of pairs actually",
        "meeting both test deadlines. Differences below condition on those pairs; failures and",
        "infeasible settings remain in the raw CSV/JSON and must not be hidden as matched wins.",
        "",
        "| Ceiling, ms | Precision | Distribution | k | Both within test ceiling | Matched recall difference, pp |",
        "|---|---|---|---:|---:|---:|",
    ]
    for item in summary:
        if item["mode"] == "latency":
            value = item["matched_product_delta_pp"]
            difference = f"{value['mean']:+.3f}" if value else "not available"
            lines.append(
                f"| {item['budget']:g} | {item['precision']} | {item['workload']} | {item['k']} | {item['matched_test_pairs']}/5 | {difference} |"
            )
    lines += [
        "",
        "## Interpretation limits and evidence",
        "",
        "Five optimizer seeds and one frozen dataset/encoder/laptop do not establish a universal",
        "winner. Candidate matching and latency constraints are distinct experiments. Single-query",
        "p50/p95 use one CPU thread; batched throughput uses four and is reported separately.",
        "Recall measures product identity; exact-vector recall is also stored. Query intervals",
        "condition on the tested optimizer seeds and are separate from seed-bootstrap intervals.",
        "",
        "[Protocol](../PROTOCOL.md) · [Plan/source/input manifest](manifest.json) · [Paired CSV](paired_results.csv)",
        "· [All summary statistics](summary.json) · [Pair records](pairs/) · [Per-query predictions and timings](predictions/)",
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return report_data


def run():
    import msvcrt

    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / "worker.lock").open("a+b")
    if lock.tell() == 0:
        lock.write(b"0")
        lock.flush()
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    stop, started = threading.Event(), time.perf_counter()
    try:
        status(
            status="running",
            phase="preflight",
            started_utc=utc(),
            completed_pairs=0,
            total_pairs=60,
        )
        threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
        write_json(OUT / "preflight.json", preflight())
        status(phase="input_verification_and_new_query_split")
        pairs, manifest, split, arrays = prepare()
        status(phase="exact_search_reference")
        exact = reference(arrays, split)
        records = []
        for number, pair in enumerate(pairs):
            records.append(evaluate_pair(pair, split, arrays, exact, number))
            status(completed_pairs=number + 1, elapsed_seconds=time.perf_counter() - started)
            gc.collect()
        status(phase="analysis_and_report", active_pair=None)
        summary = summarize(records, manifest)
        status(
            status="complete",
            phase="finished",
            finished_utc=utc(),
            elapsed_seconds=time.perf_counter() - started,
            publication_files_unchanged=summary["publication_files_unchanged"],
            report=str(OUT / "REPORT.md"),
        )
    except BaseException as error:
        status(status="failed", phase="stopped", error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        stop.set()
        lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    arguments = parser.parse_args()
    if arguments.preflight:
        print(json.dumps(preflight()))
    else:
        run()

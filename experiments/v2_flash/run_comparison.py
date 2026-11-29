"""Sequential, resumable comparison controller; safe to run detached."""

import csv
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
import traceback
import zipfile

from study_common import DATA, PLAN, RESULTS, STUDY, job_name, load_data, sha, utc, write_json

STATE = {}
STATE_LOCK = threading.RLock()


def status(**fields):
    with STATE_LOCK:
        STATE.update(fields)
        STATE.update(updated_utc=utc(), worker_pid=os.getpid())
        write_json(RESULTS / "status.json", STATE)


def heartbeat(stop):
    while not stop.wait(10):
        status()


def child(script, arguments, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        process = subprocess.Popen(
            [sys.executable, "-u", str(STUDY / script), *arguments],
            cwd=STUDY,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        status(child_pid=process.pid, child_log=str(log))
        result = process.wait()
    if result:
        raise RuntimeError(f"{script} failed with exit code {result}; see {log}")


def jobs():
    specs = []
    # No overlapping GPU work: complete FP16, then BF16, then FP32.
    for precision in PLAN["precisions_in_order"]:
        for workload in PLAN["workloads"]:
            for k in PLAN["clusters"]:
                for seed in PLAN["seeds"]:
                    cell = []
                    for budget in PLAN["flash_iterations"]:
                        cell.append(
                            dict(
                                workload=workload,
                                k=k,
                                seed=seed,
                                precision=precision,
                                method="flash_" + precision,
                                budget=budget,
                            )
                        )
                    for budget in PLAN["emeans_epochs"]:
                        cell.append(
                            dict(
                                workload=workload,
                                k=k,
                                seed=seed,
                                precision=precision,
                                method="emeans_" + precision,
                                budget=budget,
                            )
                        )
                    # Alternate algorithm order by seed to reduce systematic thermal/order bias.
                    if seed % 2:
                        cell = (
                            cell[len(PLAN["flash_iterations"]) :]
                            + cell[: len(PLAN["flash_iterations"])]
                        )
                    specs.extend(cell)
    for workload in PLAN["workloads"]:
        for k in PLAN["clusters"]:
            for seed in PLAN["seeds"]:
                specs.append(
                    dict(
                        workload=workload,
                        k=k,
                        seed=seed,
                        precision="bf16",
                        method="emeans_bf16_no_revival",
                        budget=PLAN["no_revival_epochs"],
                    )
                )
    return specs


def snapshot():
    manifest_path = RESULTS / "run_manifest.json"
    protected = [
        p for p in STUDY.iterdir() if p.suffix in {".py", ".ps1", ".toml", ".lock", ".json", ".md"}
    ]
    files = {p.name: sha(p) for p in sorted(protected)}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old["source_files"] != files:
            raise RuntimeError(
                "Study source/plan changed since this run; use a new result directory"
            )
        return
    RESULTS.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        RESULTS / "source_snapshot.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in protected:
            archive.write(path, path.name)
    packages = {
        name: importlib.metadata.version(name)
        for name in ["torch", "torchvision", "flash-kmeans", "faiss-cpu", "triton-windows", "numpy"]
    }
    write_json(
        manifest_path,
        {
            "started_utc": utc(),
            "plan": PLAN,
            "source_files": files,
            "packages": packages,
            "python": sys.version,
            "platform": platform.platform(),
            "dataset_receipt_sha256": sha(DATA / "dataset_ready.json"),
            "fit_configurations": len(jobs()),
            "scope": "Application-scale RTX 3060/Triton study; not an H100/CuTe reproduction",
        },
    )


def collect():
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((RESULTS / "fits").glob("*.json"))
    ]


def crossing_records(records):
    pairs = []
    selected = {}
    for precision in PLAN["precisions_in_order"]:
        for workload in PLAN["workloads"]:
            for k in PLAN["clusters"]:
                for seed in PLAN["seeds"]:
                    cell = [
                        r
                        for r in records
                        if r["workload"] == workload and r["k"] == k and r["seed"] == seed
                    ]
                    baseline = next(
                        r for r in cell if r["method"] == "flash_" + precision and r["budget"] == 25
                    )
                    candidates = sorted(
                        [r for r in cell if r["method"] == "emeans_" + precision],
                        key=lambda r: r["budget"],
                    )
                    cross = next(
                        (
                            r
                            for r in candidates
                            if r["validation"]["mse"] <= baseline["validation"]["mse"]
                        ),
                        None,
                    )
                    chosen = cross or candidates[-1]
                    selected[job_name(baseline)] = baseline
                    selected[job_name(chosen)] = chosen
                    initial_hashes = {r["initial_centroids_float32_sha256"] for r in cell}
                    if len(initial_hashes) != 1:
                        raise RuntimeError(
                            "Shared initialization checksum differs across algorithms or precisions"
                        )
                    pairs.append(
                        {
                            "precision": precision,
                            "workload": workload,
                            "k": k,
                            "seed": seed,
                            "baseline_job": job_name(baseline),
                            "selected_emeans_job": job_name(chosen),
                            "crossed": cross is not None,
                            "crossing_epochs": cross["budget"] if cross else None,
                            "speedup_at_validation_target": baseline["seconds"] / cross["seconds"]
                            if cross
                            else None,
                            "baseline_seconds": baseline["seconds"],
                            "baseline_validation_mse": baseline["validation"]["mse"],
                            "selected_validation_mse": chosen["validation"]["mse"],
                            "fallback_policy": None
                            if cross
                            else "Fixed maximum 10 epochs; target not reached",
                        }
                    )
    for record in records:
        if record["method"].endswith("no_revival"):
            selected[job_name(record)] = record
    return pairs, list(selected.values())


def save_summary(records, pairs):
    # Also expose the paper's BF16 e-means / FP16 Flash pairing separately from matched precision.
    paper_pairs = []
    for workload in PLAN["workloads"]:
        for k in PLAN["clusters"]:
            for seed in PLAN["seeds"]:
                cell = [
                    r
                    for r in records
                    if r["workload"] == workload and r["k"] == k and r["seed"] == seed
                ]
                target = next(r for r in cell if r["method"] == "flash_fp16" and r["budget"] == 25)
                candidates = sorted(
                    [r for r in cell if r["method"] == "emeans_bf16"], key=lambda r: r["budget"]
                )
                crossed = next(
                    (
                        r
                        for r in candidates
                        if r["validation"]["mse"] <= target["validation"]["mse"]
                    ),
                    None,
                )
                paper_pairs.append(
                    {
                        "workload": workload,
                        "k": k,
                        "seed": seed,
                        "crossed": crossed is not None,
                        "epochs": crossed["budget"] if crossed else None,
                        "speedup": target["seconds"] / crossed["seconds"] if crossed else None,
                    }
                )
    groups = []
    for precision in PLAN["precisions_in_order"]:
        for workload in PLAN["workloads"]:
            for k in PLAN["clusters"]:
                group = [
                    r
                    for r in pairs
                    if r["precision"] == precision and r["workload"] == workload and r["k"] == k
                ]
                successful = [r for r in group if r["crossed"]]
                groups.append(
                    {
                        "precision": precision,
                        "workload": workload,
                        "k": k,
                        "seeds": len(group),
                        "crossed_seeds": len(successful),
                        "median_speedup_among_crossed_seeds": statistics.median(
                            r["speedup_at_validation_target"] for r in successful
                        )
                        if successful
                        else None,
                        "emeans_faster_at_target_seeds": sum(
                            r["speedup_at_validation_target"] > 1 for r in successful
                        ),
                    }
                )
    write_json(
        RESULTS / "summary.json",
        {
            "status": "complete",
            "groups": groups,
            "matched_precision_pairs": pairs,
            "paper_precision_pairs": paper_pairs,
            "uncrossed_seeds_are_not_speedup_wins": True,
        },
    )
    columns = [
        "workload",
        "k",
        "seed",
        "precision",
        "method",
        "budget",
        "seconds",
        "training_mse",
        "validation_mse",
        "assigned_rows",
    ]
    with (RESULTS / "fits.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for record in records:
            row = {key: record[key] for key in columns if key != "validation_mse"}
            writer.writerow({**row, "validation_mse": record["validation"]["mse"]})


def run():
    # Windows closes this advisory lock when the worker exits, including after a crash.
    import msvcrt

    RESULTS.mkdir(parents=True, exist_ok=True)
    lock = (RESULTS / "worker.lock").open("a+b")
    if lock.tell() == 0:
        lock.write(b"0")
        lock.flush()
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    started = time.perf_counter()
    stop = threading.Event()
    try:
        snapshot()
        status(
            status="running",
            phase="verify_v1",
            started_utc=utc(),
            total_fits=len(jobs()),
            completed_fits=0,
        )
        threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
        child("freeze_v1.py", [], RESULTS / "logs" / "preservation.log")
        status(phase="preflight_all_precisions")
        child("preflight.py", [], RESULTS / "logs" / "preflight.log")
        status(
            phase="gpu_embedding_extraction", embedding_progress=str(DATA / "embedding_status.json")
        )
        child("prepare_features.py", [], RESULTS / "logs" / "embeddings.log")
        for number, spec in enumerate(jobs(), 1):
            name = job_name(spec)
            output = RESULTS / "fits" / f"{name}.json"
            if output.exists():
                old = json.loads(output.read_text(encoding="utf-8"))
                if (
                    old["status"] != "complete"
                    or sha(RESULTS / "centroids" / f"{name}.npy") != old["centroids_sha256"]
                ):
                    raise RuntimeError("Invalid completed fit cache: " + name)
            else:
                status(
                    phase="clustering_comparison",
                    active_precision=spec["precision"],
                    active_job=name,
                    completed_fits=number - 1,
                    current_fit=spec,
                )
                child("fit_one.py", ["--spec", json.dumps(spec)], RESULTS / "logs" / f"{name}.log")
            status(completed_fits=number)
        records = collect()
        pairs, selected = crossing_records(records)
        write_json(RESULTS / "validation_crossings.json", pairs)
        # Selection is finished before observing any test-query result.
        status(phase="held_out_product_search", selected_indexes=len(selected), completed_indexes=0)
        from retrieval import evaluate_fit, ground_truth

        features, splits, _, _ = load_data("natural")
        gallery, query, exact_ids = ground_truth(features, splits)
        for number, record in enumerate(selected, 1):
            status(active_job=job_name(record), completed_indexes=number - 1)
            evaluate_fit(record, gallery, query, exact_ids, splits)
            status(completed_indexes=number)
        save_summary(records, pairs)
        status(
            status="complete",
            phase="finished",
            active_job=None,
            elapsed_seconds=time.perf_counter() - started,
            finished_utc=utc(),
        )
    except BaseException as error:
        status(status="failed", phase="stopped", error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        stop.set()
        lock.close()


if __name__ == "__main__":
    run()

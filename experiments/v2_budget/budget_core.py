"""Native FAISS search measurements for the V2.1 budget comparison."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
SOURCE = ROOT / "experiments/v2_flash/results/comparison"
DATA = ROOT / "data/v2/stanford_online_products"
OUT = STUDY / "results"
PLAN = json.loads((STUDY / "plan.json").read_text(encoding="utf-8"))


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value, critical=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.writing")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    for attempt in range(8):
        try:
            os.replace(temporary, path)
            return True
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    if critical:
        raise PermissionError("Could not atomically write " + str(path))
    return False


def write_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def pair_name(pair):
    return f"{pair['precision']}_{pair['workload']}_k{pair['k']}_s{pair['seed']}"


def publication_hashes():
    paths = [ROOT / "README.md", ROOT / "REPORT.md"]
    paths += list((ROOT / "publishing").rglob("*.md"))
    paths += list((ROOT / "publishing").rglob("*.txt"))
    paths += list((ROOT / "publishing/templates").rglob("*.tmpl"))
    paths += [ROOT / "publishing/links.json", ROOT / "publishing/build-status.json"]
    paths += [ROOT / "dist/e-means-github.zip", ROOT / "dist/e-means-social-media.zip"]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(paths)) if p.is_file()}


def make_query_split():
    with np.load(DATA / "splits.npz") as archive:
        old = {key: archive[key] for key in archive.files}
    products, categories = old["products"], old["categories"]
    available = np.setdiff1d(np.unique(products[old["gallery"]]), np.unique(products[old["query"]]))
    rng = np.random.default_rng(PLAN["seed"])
    count = PLAN["calibration_queries"] + PLAN["evaluation_queries"]
    chosen = rng.choice(available, count, replace=False)
    queries = np.array(
        [rng.choice(old["gallery"][products[old["gallery"]] == p]) for p in chosen], dtype=np.int64
    )
    calibration = queries[: PLAN["calibration_queries"]]
    evaluation = queries[PLAN["calibration_queries"] :]
    gallery = np.setdiff1d(old["gallery"], queries)
    gallery = np.random.default_rng(PLAN["seed"] + 1).permutation(gallery)
    assert len(gallery) == 54002
    assert not np.intersect1d(products[calibration], products[evaluation]).size
    assert not np.intersect1d(products[queries], products[old["query"]]).size
    assert not np.intersect1d(queries, gallery).size
    assert np.isin(products[queries], products[gallery]).all()
    assert not np.intersect1d(products[old["fit"]], products[queries]).size
    return {
        "calibration": calibration,
        "evaluation": evaluation,
        "gallery": gallery,
        "calibration_latency": rng.choice(
            len(calibration), PLAN["calibration_latency_sample"], replace=False
        ),
        "evaluation_latency": rng.choice(
            len(evaluation), PLAN["evaluation_latency_sample"], replace=False
        ),
        "products": products,
        "categories": categories,
    }


def make_index(centers, gallery):
    centers = np.ascontiguousarray(centers, dtype=np.float32)
    quantizer = faiss.IndexFlatL2(centers.shape[1])
    quantizer.add(centers)
    index = faiss.IndexIVFFlat(quantizer, centers.shape[1], len(centers), faiss.METRIC_L2)
    index.is_trained = True
    index.parallel_mode = 0
    index.add(np.ascontiguousarray(gallery, dtype=np.float32))
    if index.ntotal != len(gallery) or not np.array_equal(quantizer.reconstruct_n(), centers):
        raise RuntimeError("Supplied centroids were not preserved")
    return index, quantizer


def outcome(ids, exact, query_products, gallery_products, categories):
    present = ids >= 0
    safe = np.maximum(ids, 0)
    relevant = present & (gallery_products[safe] == query_products[:, None])
    hits1, hits10 = relevant[:, 0], relevant.any(1)
    ann_count = ((ids[:, :, None] == exact[:, None, :]).any(2) & present).sum(1)
    rare = np.bincount(gallery_products)[query_products] <= 3
    underrepresented = categories == 1
    category_values = {
        str(int(c)): float(hits10[categories == c].mean()) for c in np.unique(categories)
    }
    metrics = {
        "product_recall_at_1": float(hits1.mean()),
        "product_recall_at_10": float(hits10.mean()),
        "ann_recall_at_10": float(ann_count.mean() / 10),
        "rare_product_recall_at_10": float(hits10[rare].mean()) if rare.any() else None,
        "rare_product_queries": int(rare.sum()),
        "underrepresented_category_recall_at_10": float(hits10[underrepresented].mean())
        if underrepresented.any()
        else None,
        "underrepresented_category_queries": int(underrepresented.sum()),
        "macro_supercategory_recall_at_10": float(np.mean(list(category_values.values()))),
        "per_supercategory_recall_at_10": category_values,
        "missing_result_slots": int((~present).sum()),
    }
    return metrics, {
        "ids": ids.astype(np.int32),
        "product_hit1": hits1,
        "product_hit10": hits10,
        "ann_hits10": ann_count.astype(np.uint8),
    }


def params(nprobe, budget=0):
    result = faiss.SearchParametersIVF()
    result.nprobe = int(nprobe)
    result.max_codes = int(budget)
    return result


def batch_search(index, queries, parameters, repeats=3):
    faiss.omp_set_num_threads(PLAN["batch_threads"])
    index.search(queries, 10, params=parameters)
    times, counts, first = [], [], None
    for repeat in range(repeats):
        faiss.cvar.indexIVF_stats.reset()
        started = time.perf_counter_ns()
        _, ids = index.search(queries, 10, params=parameters)
        times.append((time.perf_counter_ns() - started) / 1e9)
        counts.append(int(faiss.cvar.indexIVF_stats.ndis))
        if parameters.max_codes and counts[-1] != len(queries) * parameters.max_codes:
            raise RuntimeError("Native candidate budget was not exact")
        if repeat == 0:
            first = ids.copy()
        elif not np.array_equal(first, ids):
            raise RuntimeError("Repeated fixed-index search changed predictions")
    return first, {
        "batch_seconds_calls": times,
        "batch_seconds_median": float(np.median(times)),
        "queries_per_second": len(queries) / float(np.median(times)),
        "amortized_ms_per_query": 1000 * float(np.median(times)) / len(queries),
        "gallery_distance_counts": counts,
        "mean_gallery_distances": counts[0] / len(queries),
        "candidate_cap_verified": bool(parameters.max_codes),
        "nprobe": int(parameters.nprobe),
    }


def latency_search(index, queries, sample, parameters, seed):
    faiss.omp_set_num_threads(PLAN["single_query_threads"])
    # Single-query warmup, outside measurement, using the same path as the timed calls.
    for i in sample[: min(20, len(sample))]:
        index.search(queries[i : i + 1], 10, params=parameters)
    durations = np.empty((PLAN["latency_repeats"], len(sample)), dtype=np.float64)
    rng = np.random.default_rng(seed)
    for repeat in range(PLAN["latency_repeats"]):
        for position in rng.permutation(len(sample)):
            i = int(sample[position])
            q = queries[i : i + 1]
            started = time.perf_counter_ns()
            index.search(q, 10, params=parameters)
            durations[repeat, position] = (time.perf_counter_ns() - started) / 1e6
    return {
        "p50_ms": float(np.quantile(durations, 0.50)),
        "p95_ms": float(np.quantile(durations, 0.95)),
        "p99_ms": float(np.quantile(durations, 0.99)),
        "calls": int(durations.size),
        "queries": len(sample),
        "threads": PLAN["single_query_threads"],
    }, durations


def choose_latency(profiles, ceiling):
    feasible = [
        row
        for row in profiles
        if row["latency"]["p95_ms"] <= ceiling * PLAN["calibration_headroom"]
    ]
    if not feasible:
        return None
    return min(
        feasible,
        key=lambda row: (
            -row["metrics"]["product_recall_at_10"],
            row["latency"]["p95_ms"],
            row["nprobe"],
        ),
    )


def preflight():
    if faiss.__version__ != "1.16.0":
        raise RuntimeError("This experiment is pinned to FAISS 1.16.0")
    faiss.omp_set_num_threads(1)
    rng = np.random.default_rng(716)
    gallery = rng.normal(size=(1000, 16)).astype(np.float32)
    queries = rng.normal(size=(12, 16)).astype(np.float32)
    index, _ = make_index(gallery[:8].copy(), gallery)
    for budget in [17, 31, 127]:
        for query in queries:
            faiss.cvar.indexIVF_stats.reset()
            index.search(query[None], 10, params=params(8, budget))
            if faiss.cvar.indexIVF_stats.ndis != budget:
                raise RuntimeError("Per-query native budget overshoot/undershoot")
    flat = faiss.IndexFlatL2(16)
    flat.add(gallery)
    expected_d, expected_i = flat.search(queries, 10)
    d, i = index.search(queries, 10, params=params(8, len(gallery)))
    if not np.array_equal(i, expected_i) or not np.allclose(d, expected_d, atol=1e-4):
        raise RuntimeError("Full-budget search disagrees with exact neighbors")
    m, _ = outcome(
        np.full((2, 10), -1),
        np.tile(np.arange(10), (2, 1)),
        np.ones(2, dtype=int),
        np.ones(20, dtype=int),
        np.ones(2, dtype=int),
    )
    if m["product_recall_at_10"] or m["ann_recall_at_10"]:
        raise RuntimeError("Missing IDs counted as matches")
    profiles = [
        {"nprobe": 1, "latency": {"p95_ms": 0.02}, "metrics": {"product_recall_at_10": 0.3}},
        {"nprobe": 4, "latency": {"p95_ms": 0.2}, "metrics": {"product_recall_at_10": 0.9}},
    ]
    if choose_latency(profiles, 0.1)["nprobe"] != 1 or choose_latency(profiles, 0.001) is not None:
        raise RuntimeError("Latency feasibility/selection is incorrect")
    return {
        "status": "passed",
        "faiss": faiss.__version__,
        "strict_per_query_caps_checked": 36,
        "all_gallery_budget_matches_exact": True,
        "missing_ids_masked": True,
        "latency_selection_and_infeasibility_checked": True,
        "checked_utc": utc(),
    }

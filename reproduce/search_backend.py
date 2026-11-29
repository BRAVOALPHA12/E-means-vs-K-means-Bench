"""Native FAISS primitives shared across independent reproductions."""

import time

import faiss
import numpy as np
from common import PLAN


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

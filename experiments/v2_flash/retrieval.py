"""Inject learned centroids into IVF-Flat without running another clustering fit."""

import statistics
import time

import numpy as np
from study_common import PLAN, RESULTS, job_name, sha, write_json


def make_index(centers, gallery):
    import faiss

    centers = np.ascontiguousarray(centers, dtype=np.float32)
    gallery = np.ascontiguousarray(gallery, dtype=np.float32)
    quantizer = faiss.IndexFlatL2(centers.shape[1])
    quantizer.add(centers)
    index = faiss.IndexIVFFlat(quantizer, centers.shape[1], len(centers), faiss.METRIC_L2)
    index.is_trained = True
    # Never call index.train(): that would replace the measured method's centers.
    index.add(gallery)
    if index.ntotal != len(gallery) or not np.array_equal(quantizer.reconstruct_n(), centers):
        raise RuntimeError("IVF index did not preserve the supplied centers")
    return index, quantizer


def retrieval_metrics(ids, exact_ids, query_products, gallery_products, query_categories):
    safe = np.maximum(ids, 0)
    relevant = (ids >= 0) & (gallery_products[safe] == query_products[:, None])
    exact_hits = (ids[:, :, None] == exact_ids[:, None, :]).any(2) & (ids >= 0)
    one = relevant[:, 0]
    ten = relevant[:, :10].any(1)
    match_counts = np.bincount(gallery_products)
    rare = match_counts[query_products] <= 3
    rare_category = query_categories == PLAN["rare_superclass"]
    by_category = {
        str(int(c)): float(ten[query_categories == c].mean()) for c in np.unique(query_categories)
    }
    return {
        "ann_recall_at_10": float(exact_hits.sum(1).mean() / exact_ids.shape[1]),
        "product_recall_at_1": float(one.mean()),
        "product_recall_at_10": float(ten.mean()),
        "macro_supercategory_product_recall_at_10": float(np.mean(list(by_category.values()))),
        "per_supercategory_product_recall_at_10": by_category,
        "rare_product_recall_at_10": float(ten[rare].mean()) if rare.any() else None,
        "rare_product_query_count": int(rare.sum()),
        "underrepresented_category_product_recall_at_10": float(ten[rare_category].mean())
        if rare_category.any()
        else None,
        "underrepresented_category_query_count": int(rare_category.sum()),
        "returned_candidate_slots_missing": int((ids < 0).sum()),
    }


def ground_truth(features, splits):
    import faiss

    faiss.omp_set_num_threads(PLAN["search_threads"])
    gallery = np.ascontiguousarray(features[splits["gallery"]], dtype=np.float32)
    query = np.ascontiguousarray(features[splits["query"]], dtype=np.float32)
    path = RESULTS / "exact_neighbors.npz"
    if path.exists():
        with np.load(path) as archive:
            ids = archive["ids"]
        return gallery, query, ids
    index = faiss.IndexFlatL2(gallery.shape[1])
    index.add(gallery)
    started = time.perf_counter()
    distances, ids = index.search(query, 10)
    np.savez_compressed(path, ids=ids, squared_distances=distances)
    metrics = retrieval_metrics(
        ids,
        ids,
        splits["products"][splits["query"]],
        splits["products"][splits["gallery"]],
        splits["categories"][splits["query"]],
    )
    write_json(
        RESULTS / "exact_search.json",
        {
            "status": "complete",
            "search_seconds": time.perf_counter() - started,
            "gallery_images": len(gallery),
            "query_images": len(query),
            "threads": PLAN["search_threads"],
            **metrics,
        },
    )
    return gallery, query, ids


def evaluate_fit(record, gallery, query, exact_ids, splits):
    import faiss

    faiss.omp_set_num_threads(PLAN["search_threads"])
    name = job_name(record)
    output = RESULTS / "retrieval" / f"{name}.json"
    if output.exists():
        return __import__("json").loads(output.read_text(encoding="utf-8"))
    centroid_path = RESULTS / "centroids" / f"{name}.npy"
    if sha(centroid_path) != record["centroids_sha256"]:
        raise RuntimeError("Learned centroid checksum mismatch")
    centers = np.load(centroid_path)
    started = time.perf_counter()
    index, quantizer = make_index(centers, gallery)
    build_seconds = time.perf_counter() - started
    sizes = np.array([index.invlists.list_size(i) for i in range(index.nlist)])
    rows = []
    for nprobe in PLAN["nprobe"]:
        index.nprobe = min(nprobe, index.nlist)
        # Warm up the complete query batch and then report throughput-oriented batch timing.
        index.search(query, 10)
        timings = []
        for _ in range(PLAN["search_repeats"]):
            started = time.perf_counter()
            _, ids = index.search(query, 10)
            timings.append(time.perf_counter() - started)
        _, lists = quantizer.search(query, index.nprobe)
        candidate_counts = sizes[lists].sum(1)
        rows.append(
            {
                "nprobe": index.nprobe,
                "batch_search_seconds": statistics.median(timings),
                "batch_search_seconds_calls": timings,
                "amortized_ms_per_query": statistics.median(timings) * 1000 / len(query),
                "queries_per_second": len(query) / statistics.median(timings),
                "mean_gallery_candidates": float(candidate_counts.mean()),
                "gallery_fraction_scanned": float(candidate_counts.mean() / len(gallery)),
                **retrieval_metrics(
                    ids,
                    exact_ids,
                    splits["products"][splits["query"]],
                    splits["products"][splits["gallery"]],
                    splits["categories"][splits["query"]],
                ),
            }
        )
    result = {
        "status": "complete",
        "fit_job": name,
        "index": "FAISS CPU IVF-Flat with supplied centroids",
        "index_retrained": False,
        "index_build_seconds": build_seconds,
        "fit_plus_index_build_seconds": record["seconds"] + build_seconds,
        "search_threads": PLAN["search_threads"],
        "query_count": len(query),
        "gallery_count": len(gallery),
        "empty_gallery_lists": int((sizes == 0).sum()),
        "max_gallery_list": int(sizes.max()),
        "list_size_coefficient_of_variation": float(sizes.std() / sizes.mean()),
        "search": rows,
    }
    write_json(output, result)
    return result

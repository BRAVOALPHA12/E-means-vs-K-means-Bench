"""Generic target-label retrieval for products and flower categories."""

from __future__ import annotations

import math
import time

import numpy as np
from common import (
    EXPERIMENT,
    OUT,
    PLAN,
    check_workspace,
    job_name,
    jobs,
    load_features,
    load_split,
    read,
    save_arrays,
    search_engine,
    sha,
    write,
)


def metrics(ids, exact, query_labels, gallery_labels, groups):
    valid = ids >= 0
    relevant = valid & (gallery_labels[np.maximum(ids, 0)] == query_labels[:, None])
    hit1, hit10 = relevant[:, 0], relevant.any(1)
    ann_hits = ((ids[:, :, None] == exact[:, None, :]).any(2) & valid).sum(1)
    per_group = {str(int(g)): float(hit10[groups == g].mean()) for g in np.unique(groups)}
    summary = {
        "target_recall_at_1": float(hit1.mean()),
        "target_recall_at_10": float(hit10.mean()),
        "ann_recall_at_10": float(ann_hits.mean() / 10),
        "macro_group_recall_at_10": float(np.mean(list(per_group.values()))),
        "per_group_recall_at_10": per_group,
        "missing_slots": int((~valid).sum()),
    }
    return summary, {
        "ids": ids.astype(np.int32),
        "target_hit1": hit1,
        "target_hit10": hit10,
        "ann_hits10": ann_hits.astype(np.uint8),
    }


def choose(profiles, ceiling):
    feasible = [
        row for row in profiles if row["latency"]["p95_ms"] <= ceiling * PLAN["latency_headroom"]
    ]
    return (
        min(
            feasible,
            key=lambda r: (
                -r["metrics"]["target_recall_at_10"],
                r["latency"]["p95_ms"],
                r["nprobe"],
            ),
        )
        if feasible
        else None
    )


def pair_name(pair):
    return f"{pair['dataset']}_{pair['encoder']}_{pair['precision']}_k{pair['k']}_s{pair['seed']}"


def reference(dataset, encoder, arrays):
    import faiss

    path = OUT / "retrieval" / f"reference_{dataset}_{encoder}.npz"
    if path.exists():
        with np.load(path) as archive:
            return {key: archive[key] for key in ["calibration", "evaluation"]}
    faiss.omp_set_num_threads(PLAN["batch_threads"])
    flat = faiss.IndexFlatL2(arrays["gallery"].shape[1])
    flat.add(arrays["gallery"])
    ids = {name: flat.search(arrays[name], 10)[1] for name in ["calibration", "evaluation"]}
    save_arrays(path, **ids)
    return ids


def evaluate_pair(pair, split, arrays, exact):
    if EXPERIMENT == "v2":
        return evaluate_fixed_probes(pair, split, arrays, exact)
    engine = search_engine()
    name = pair_name(pair)
    destination = OUT / "retrieval" / (name + ".json")
    prediction_path = destination.with_suffix(".npz")
    if destination.exists():
        old = read(destination)
        if sha(prediction_path) != old["prediction_sha256"]:
            raise ValueError("Retrieval cache changed")
        return old
    generator = np.random.default_rng(PLAN["seed"])
    samples = {
        subset: generator.choice(
            len(arrays[subset]),
            min(PLAN[subset + "_latency_sample"], len(arrays[subset])),
            replace=False,
        )
        for subset in ["calibration", "evaluation"]
    }
    saved, indexes, quantizers = {}, {}, []
    record = {
        "pair": pair,
        "target_kind": PLAN["datasets"][pair["dataset"]]["metric"],
        "calibration": {"flash": [], "emeans": []},
        "candidate_budgets": {},
        "latency_ceilings": {},
        "index_retrained": False,
        "index_build_seconds": {},
    }
    order = ["flash", "emeans"] if pair["seed"] % 2 == 0 else ["emeans", "flash"]
    for method in order:
        path = OUT / "centroids" / (pair["baseline" if method == "flash" else "emeans"] + ".npy")
        centers = np.load(path)
        started = time.perf_counter()
        index, quantizer = engine.make_index(centers, arrays["gallery"])
        record["index_build_seconds"][method] = time.perf_counter() - started
        indexes[method] = index
        quantizers.append(quantizer)
    gallery_labels = split["labels"][split["gallery"]]

    def capture(prefix, ids, subset):
        result, values = metrics(
            ids,
            exact[subset],
            split["labels"][split[subset]],
            gallery_labels,
            split["categories"][split[subset]],
        )
        for key, value in values.items():
            saved[prefix + "_" + key] = value
        return result

    probes = sorted({min(value, pair["k"]) for value in PLAN["nprobe_grid"]})
    for i, nprobe in enumerate(probes):
        for method in order if i % 2 == 0 else order[::-1]:
            parameters = engine.params(nprobe)
            ids, _ = engine.batch_search(
                indexes[method], arrays["calibration"], parameters, repeats=1
            )
            prefix = f"{method}_cal_np{nprobe}"
            quality = capture(prefix, ids, "calibration")
            latency, values = engine.latency_search(
                indexes[method],
                arrays["calibration"],
                samples["calibration"],
                parameters,
                PLAN["seed"] + nprobe,
            )
            saved[prefix + "_latency_ms"] = values
            record["calibration"][method].append(
                {"nprobe": nprobe, "metrics": quality, "latency": latency}
            )
    choices = {
        str(limit): {method: choose(record["calibration"][method], limit) for method in order}
        for limit in PLAN["latency_ceilings_ms"]
    }
    record["calibration_choices"] = choices
    settings = PLAN["candidate_budgets"] if EXPERIMENT == "budget" else PLAN["candidate_fractions"]
    for i, fraction in enumerate(settings):
        budget = (
            min(len(arrays["gallery"]), int(fraction))
            if EXPERIMENT == "budget"
            else max(10, min(len(arrays["gallery"]), math.ceil(len(arrays["gallery"]) * fraction)))
        )
        result = {"gallery_fraction": fraction, "exact_gallery_budget": budget}
        for method in order if i % 2 == 0 else order[::-1]:
            ids, timing = engine.batch_search(
                indexes[method], arrays["evaluation"], engine.params(pair["k"], budget)
            )
            prefix = f"{method}_candidates_{budget}"
            result[method] = {
                "metrics": capture(prefix, ids, "evaluation"),
                "timing": timing,
                "prediction_prefix": prefix,
            }
        record["candidate_budgets"][str(fraction)] = result
    unique = {
        method: {
            choice[method]["nprobe"] for choice in choices.values() if choice[method] is not None
        }
        for method in order
    }
    if EXPERIMENT == "budget":
        for method in unique:
            unique[method].update(min(p, pair["k"]) for p in PLAN["control_nprobe"])
    tested = {method: {} for method in order}
    for i, nprobe in enumerate(sorted(set().union(*unique.values()))):
        for method in order if i % 2 == 0 else order[::-1]:
            if nprobe not in unique[method]:
                continue
            parameters = engine.params(nprobe)
            ids, batch = engine.batch_search(indexes[method], arrays["evaluation"], parameters)
            prefix = f"{method}_test_np{nprobe}"
            latency, times = engine.latency_search(
                indexes[method],
                arrays["evaluation"],
                samples["evaluation"],
                parameters,
                PLAN["seed"] + 900 + nprobe,
            )
            saved[prefix + "_latency_ms"] = times
            tested[method][nprobe] = {
                "metrics": capture(prefix, ids, "evaluation"),
                "timing": batch,
                "latency": latency,
                "prediction_prefix": prefix,
                "nprobe": nprobe,
            }
    for ceiling in PLAN["latency_ceilings_ms"]:
        row = {}
        for method in order:
            choice = choices[str(ceiling)][method]
            if choice is None:
                row[method] = {"calibration_feasible": False, "test_deadline_met": False}
            else:
                value = tested[method][choice["nprobe"]]
                row[method] = {
                    **value,
                    "calibration_feasible": True,
                    "test_deadline_met": value["latency"]["p95_ms"] <= ceiling,
                }
        row["both_test_deadlines_met"] = all(row[m]["test_deadline_met"] for m in order)
        record["latency_ceilings"][str(ceiling)] = row
    for subset in samples:
        saved[subset + "_latency_source_rows"] = split[subset][samples[subset]]
        saved[subset + "_source_rows"] = split[subset]
    saved["gallery_source_rows"] = split["gallery"]
    save_arrays(prediction_path, **saved)
    record.update(status="complete", prediction_sha256=sha(prediction_path))
    write(destination, record)
    return record


def evaluate_fixed_probes(pair, split, arrays, exact):
    """V2's original fixed-probe search and no-revival control, rebuilt independently."""
    engine = search_engine()
    name = pair_name(pair)
    destination = OUT / "retrieval" / (name + ".json")
    prediction = destination.with_suffix(".npz")
    if destination.exists():
        row = read(destination)
        if row["prediction_sha256"] != sha(prediction):
            raise ValueError("Cached search predictions changed")
        return row
    methods = {"flash": pair["baseline"], "emeans": pair["emeans"]}
    if pair["precision"] == "bf16":
        spec = next(
            s
            for s in jobs()
            if s["dataset"] == pair["dataset"]
            and s["encoder"] == pair["encoder"]
            and s["k"] == pair["k"]
            and s["seed"] == pair["seed"]
            and s["method"].endswith("no_revival")
        )
        methods["no_revival"] = job_name(spec)
    saved, measured = {}, {}
    gallery_labels = split["labels"][split["gallery"]]
    for method, model in methods.items():
        index, quantizer = engine.make_index(
            np.load(OUT / "centroids" / (model + ".npy")), arrays["gallery"]
        )
        for nprobe in PLAN["control_nprobe"]:
            ids, timing = engine.batch_search(
                index, arrays["evaluation"], engine.params(min(nprobe, pair["k"]))
            )
            result, predictions = metrics(
                ids,
                exact["evaluation"],
                split["labels"][split["evaluation"]],
                gallery_labels,
                split["categories"][split["evaluation"]],
            )
            prefix = f"{method}_np{nprobe}"
            measured[prefix] = {"metrics": result, "timing": timing}
            saved.update({prefix + "_" + k: v for k, v in predictions.items()})
        del index, quantizer
    saved["evaluation_source_rows"] = split["evaluation"]
    saved["gallery_source_rows"] = split["gallery"]
    save_arrays(prediction, **saved)
    result = {
        "status": "complete",
        "pair": pair,
        "fixed_nprobe": measured,
        "prediction_sha256": sha(prediction),
    }
    write(destination, result)
    return result


def evaluate_all():
    check_workspace()
    pairs = read(OUT / "selection.json")["pairs"]
    records = []
    for dataset in PLAN["datasets"]:
        split = load_split(dataset)
        for encoder in PLAN["encoders"]:
            features, _ = load_features(dataset, encoder)
            arrays = {
                name: np.ascontiguousarray(features[split[name]], dtype=np.float32)
                for name in ["calibration", "evaluation", "gallery"]
            }
            exact = reference(dataset, encoder, arrays)
            for pair in pairs:
                if pair["dataset"] == dataset and pair["encoder"] == encoder:
                    check_workspace()
                    records.append(evaluate_pair(pair, split, arrays, exact))
                    write(
                        OUT / "retrieval_progress.json",
                        {
                            "status": "running",
                            "completed_pairs": len(records),
                            "total_pairs": len(pairs),
                        },
                    )
    write(
        OUT / "retrieval_progress.json",
        {"status": "complete", "completed_pairs": len(records), "total_pairs": len(pairs)},
    )
    return records

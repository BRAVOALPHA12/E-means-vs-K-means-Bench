"""Fresh paired timings, validation-only selection and later held-out scoring."""

from __future__ import annotations

import json

import numpy as np
from common import (
    DATA,
    EXPERIMENT,
    OUT,
    PLAN,
    check_workspace,
    job_name,
    jobs,
    legacy_fit,
    load_features,
    load_split,
    read,
    sha,
    write,
)


def fit_one(spec):
    check_workspace()
    features, metadata = load_features(spec["dataset"], spec["encoder"])
    split = load_split(spec["dataset"])
    if metadata["split_sha256"] != sha(DATA / spec["dataset"] / "splits.npz"):
        raise ValueError("Feature/split identity mismatch")
    helper = legacy_fit()
    train = np.ascontiguousarray(features[split["fit"]], dtype=np.float32)
    validation = np.ascontiguousarray(features[split["validation"]], dtype=np.float32)
    categories = split["categories"][split["validation"]]
    # No clustering-test or retrieval-query feature is supplied to this fit/selection path.
    natural_ids = split.get("natural_validation", split["validation"])
    natural = np.ascontiguousarray(features[natural_ids], dtype=np.float32)
    centers, result = helper.fit_arrays(
        train, validation, natural, (categories, split["categories"][natural_ids]), spec
    )
    if EXPERIMENT == "v2_1":
        result.pop("natural_distribution_validation", None)
    result.update(
        dataset=spec["dataset"],
        encoder=spec["encoder"],
        feature_sha256=metadata["features_sha256"],
        split_sha256=metadata["split_sha256"],
        initial_source_rows=split["fit"][result["initial_row_positions"]].tolist(),
        historical_fit_time_reused=False,
        clustering_test_scored=False,
    )
    name = job_name(spec)
    path = OUT / "centroids" / (name + ".npy")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, centers)
    result["centroids_sha256"] = sha(path)
    write(OUT / "fits" / (name + ".json"), result)


def select_model(baseline, candidates):
    candidates = sorted(candidates, key=lambda row: row["budget"])
    crossing = next(
        (r for r in candidates if r["validation"]["mse"] <= baseline["validation"]["mse"]), None
    )
    selected = crossing or candidates[-1]
    return selected, crossing is not None


def select_all():
    inventory = []
    for spec in jobs():
        record = read(OUT / "fits" / (job_name(spec) + ".json"))
        if record["status"] != "complete" or record["centroids_sha256"] != sha(
            OUT / "centroids" / (job_name(spec) + ".npy")
        ):
            raise ValueError("Invalid saved fit")
        inventory.append((spec, record))
    pairs = []
    cells = sorted(
        {(s["dataset"], s["encoder"], s["precision"], s["k"], s["seed"]) for s, _ in inventory}
    )
    for dataset, encoder, precision, k, seed in cells:
        group = [
            (spec, row)
            for spec, row in inventory
            if (spec["dataset"], spec["encoder"], spec["precision"], spec["k"], spec["seed"])
            == (dataset, encoder, precision, k, seed)
        ]
        baseline = next(
            row
            for spec, row in group
            if spec["method"].startswith("flash_") and spec["budget"] == 25
        )
        candidates = [
            row
            for spec, row in group
            if spec["method"].startswith("emeans_") and not spec["method"].endswith("no_revival")
        ]
        chosen, crossed = select_model(baseline, candidates)
        if len({row["initial_centroids_float32_sha256"] for _, row in group}) != 1:
            raise ValueError("Paired initialization differs")
        bspec = next(spec for spec, row in group if row is baseline)
        espec = next(spec for spec, row in group if row is chosen)
        pairs.append(
            {
                "dataset": dataset,
                "encoder": encoder,
                "precision": precision,
                "k": k,
                "seed": seed,
                "baseline": job_name(bspec),
                "emeans": job_name(espec),
                "crossed_validation_target": crossed,
                "emeans_epochs": chosen["budget"],
                "speedup_at_validation_target": baseline["seconds"] / chosen["seconds"]
                if crossed
                else None,
                "validation_mse_ratio": chosen["validation"]["mse"] / baseline["validation"]["mse"],
            }
        )
    write(
        OUT / "selection.json",
        {
            "status": "complete",
            "pairs": pairs,
            "clustering_test_used_for_selection": False,
            "retrieval_outcomes_used_for_selection": False,
        },
    )
    return pairs


def score_held_out():
    check_workspace()
    # Selection is persisted before this function ever materializes test embeddings.
    selection_path = OUT / "selection.json"
    selection = read(selection_path)
    if selection["clustering_test_used_for_selection"]:
        raise ValueError("Invalid selection receipt")
    helper = legacy_fit()
    helper.gpu_setup()
    results = []
    for pair in selection["pairs"]:
        split = load_split(pair["dataset"])
        features, _ = load_features(pair["dataset"], pair["encoder"])
        ids = split["clustering_test"]
        scores = {}
        for method in ["baseline", "emeans"]:
            centers = np.load(OUT / "centroids" / (pair[method] + ".npy"))
            scores[method] = helper.score_centers(features, ids, centers, split["categories"])
        results.append(
            {
                **pair,
                "clustering_test": scores,
                "test_mse_ratio": scores["emeans"]["mse"] / scores["baseline"]["mse"],
            }
        )
    write(
        OUT / "clustering_test.json",
        {
            "status": "complete",
            "selection_sha256": sha(selection_path),
            "pairs": results,
            "raw_mse_compared_only_within_feature_space": True,
        },
    )


def gpu_preflight():
    check_workspace()
    import torch
    from features import load_encoder

    helper = legacy_fit()
    helper.gpu_setup()
    if "bf16" in PLAN["precisions"] and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The planned BF16 control requires GPU support")
    memory = {}
    for encoder, settings in PLAN["encoders"].items():
        model, _, identity = load_encoder(encoder)
        batch_size = PLAN["embedding_batch_size"][encoder]
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            output = model(torch.zeros((batch_size, 3, 224, 224), device="cuda"))
        torch.cuda.synchronize()
        if output.shape != (batch_size, settings["dimension"]) or not bool(
            torch.isfinite(output).all()
        ):
            raise ValueError("Encoder forward check failed")
        memory[encoder] = {
            "identity": identity,
            "batch_size": batch_size,
            "planned_batch_peak_bytes": torch.cuda.max_memory_allocated(),
        }
        del model, output
        torch.cuda.empty_cache()
        torch.manual_seed(77)
        x = torch.nn.functional.normalize(
            torch.randn(2048, settings["dimension"], device="cuda"), dim=1
        )
        for precision in PLAN["precisions"]:
            for algorithm in ["flash", "emeans"]:
                dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[
                    precision
                ]
                values = x.to(dtype) if algorithm == "flash" else x
                spec = {
                    "method": algorithm + "_" + precision,
                    "precision": precision,
                    "budget": 2,
                    "k": 32,
                    "seed": 10,
                }
                centers, _ = helper.solve(values, values[:32].clone(), spec)
                torch.cuda.synchronize()
                if centers.shape != (32, settings["dimension"]) or not bool(
                    torch.isfinite(centers).all()
                ):
                    raise ValueError("Clustering kernel compatibility check failed")
        del x, values, centers
    write(
        OUT / "gpu_preflight.json",
        {
            "status": "passed",
            "gpu": torch.cuda.get_device_name(),
            "encoders": memory,
            "precision_checks": PLAN["precisions"],
        },
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--spec")
    group.add_argument("--gpu-check", action="store_true")
    group.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.spec:
        fit_one(json.loads(args.spec))
    elif args.gpu_check:
        gpu_preflight()
    else:
        score_held_out()

"""One isolated, warmed GPU fit with an external, common loss scorer."""

import argparse
import gc
import importlib.metadata
import inspect
import json
import statistics
import time

import numpy as np
from study_common import (
    PLAN,
    RESULTS,
    gpu_setup,
    job_name,
    load_data,
    plain,
    score_centers,
    sha,
    utc,
    write_json,
)


def solve(x, initial, spec, budget=None):
    import torch

    budget = spec["budget"] if budget is None else budget
    method = spec["method"]
    if method.startswith("flash_"):
        from flash_kmeans import batch_kmeans_Euclid

        if batch_kmeans_Euclid.__module__ != "flash_kmeans.kmeans_triton_impl":
            raise RuntimeError("Flash-KMeans fell back from its Triton implementation")
        labels, centers, iterations = batch_kmeans_Euclid(
            x[None],
            spec["k"],
            max_iters=int(budget),
            tol=-1,
            init_centroids=initial[None].clone(),
            verbose=False,
        )
        if int(iterations) != int(budget):
            raise RuntimeError("Flash-KMeans stopped before its requested iteration budget")
        del labels
        return centers[0], {
            "iterations": int(iterations),
            "assigned_rows": len(x) * int(budget),
            "empty_cluster_policy": "upstream Flash-KMeans",
            "source_modified": False,
        }
    from faiss.contrib.e_means import QuantizedEmeans
    from faiss.contrib.e_means.quantizer import CastQuantizer

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[
        spec["precision"]
    ]
    extra = {"unused_threshold": 0.0} if method.endswith("no_revival") else {}
    model = QuantizedEmeans(
        x.shape[1],
        spec["k"],
        nepochs=budget,
        seed=spec["seed"],
        batch_law=PLAN["batch_law"],
        assignment_backend="triton",
        capture_assignments=False,
        quantizer=None if dtype == torch.float32 else CastQuantizer(x.shape[1], dtype),
        **extra,
    )
    centers, _ = model.train(x, init_centroids=initial.clone())
    return centers, {
        "recipe": model.recipe,
        "assigned_rows": sum(model.recipe["epoch_rows"]),
        "cluster_revivals": model.n_splits,
        "unused_threshold": model._unused_threshold,
        "source_modified": False,
    }


def fit_arrays(train, validation, all_validation, categories, spec):
    torch = gpu_setup()
    if importlib.metadata.version("flash-kmeans") != "0.3.1":
        raise RuntimeError("Expected the paper's Flash-KMeans release 0.3.1")
    torch.manual_seed(spec["seed"])
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[
        spec["precision"]
    ]
    generator = torch.Generator(device="cuda").manual_seed(spec["seed"])
    initial_rows = (
        torch.randperm(len(train), generator=generator, device="cuda")[: spec["k"]].cpu().numpy()
    )
    initial_float = np.ascontiguousarray(train[initial_rows], dtype=np.float32)
    torch.cuda.synchronize()
    started = time.perf_counter()
    # Paper route: Flash input resident in its computation dtype; e-means casts FP32 per batch.
    x = torch.as_tensor(
        np.ascontiguousarray(train),
        device="cuda",
        dtype=dtype if spec["method"].startswith("flash_") else torch.float32,
    )
    initial = torch.as_tensor(
        initial_float,
        device="cuda",
        dtype=dtype if spec["method"].startswith("flash_") else torch.float32,
    )
    torch.cuda.synchronize()
    upload_seconds = time.perf_counter() - started
    started = time.perf_counter()
    warm, _ = solve(x, initial, spec, 2 if spec["method"].startswith("flash_") else None)
    torch.cuda.synchronize()
    warmup_seconds = time.perf_counter() - started
    del warm
    seconds, cpu_seconds, peaks, first_centers, first_extra = [], [], [], None, None
    output_dtype = None
    for repeat in range(3):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        base_memory = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        cpu_start, started = time.process_time(), time.perf_counter()
        centers, extra = solve(x, initial, spec)
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - started)
        cpu_seconds.append(time.process_time() - cpu_start)
        peaks.append(
            {
                "total_bytes": torch.cuda.max_memory_allocated(),
                "extra_bytes": torch.cuda.max_memory_allocated() - base_memory,
            }
        )
        if repeat == 0:
            output_dtype = str(centers.dtype)
            first_centers, first_extra = centers.detach().float().cpu().numpy().copy(), plain(extra)
        if not bool(torch.isfinite(centers).all()):
            raise RuntimeError("Nonfinite centroids")
        del centers, extra
        if seconds[0] >= 2.0:
            break
    training_indices = np.arange(len(train), dtype=np.int64)
    validation_indices = np.arange(len(validation), dtype=np.int64)
    overall_indices = np.arange(len(all_validation), dtype=np.int64)
    training_score = score_centers(
        train, training_indices, first_centers, np.zeros(len(train), dtype=np.int64)
    )
    validation_score = score_centers(validation, validation_indices, first_centers, categories[0])
    natural_validation_score = score_centers(
        all_validation, overall_indices, first_centers, categories[1]
    )
    from pathlib import Path

    from faiss.contrib.e_means import QuantizedEmeans
    from flash_kmeans import batch_kmeans_Euclid

    flash_source = Path(inspect.getfile(batch_kmeans_Euclid))
    e_source = Path(inspect.getfile(QuantizedEmeans)).parent
    e_digest = __import__("hashlib").sha256()
    for source in sorted(e_source.glob("*.py")):
        e_digest.update(source.name.encode() + source.read_bytes())
    result = {
        "status": "complete",
        "completed_utc": utc(),
        **spec,
        "training_rows": len(train),
        "dimension": train.shape[1],
        "seconds": statistics.median(seconds),
        "seconds_calls": seconds,
        "cpu_seconds_calls": cpu_seconds,
        "gpu_peak_memory": peaks,
        "warmup_seconds": warmup_seconds,
        "upload_seconds": upload_seconds,
        "fit_plus_upload_seconds": statistics.median(seconds) + upload_seconds,
        "initial_centroids_float32_sha256": __import__("hashlib")
        .sha256(initial_float.tobytes())
        .hexdigest(),
        "training_mse": training_score["mse"],
        "validation": validation_score,
        "natural_distribution_validation": natural_validation_score,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "flash_kmeans": importlib.metadata.version("flash-kmeans"),
        "faiss": importlib.metadata.version("faiss-cpu"),
        "triton_windows": importlib.metadata.version("triton-windows"),
        "triton_f32_default": "ieee",
        "torch_tf32": False,
        "resident_training_dtype": str(x.dtype),
        "native_output_centroid_dtype": output_dtype,
        "flash_source_sha256": sha(flash_source),
        "emeans_sources_sha256": e_digest.hexdigest(),
        "initial_row_positions": initial_rows.tolist(),
        **first_extra,
    }
    del x, initial
    return first_centers, result


def run(spec):
    features, splits, fit_ids, val_ids = load_data(spec["workload"])
    train, validation = np.array(features[fit_ids]), np.array(features[val_ids])
    all_validation = np.array(features[splits["validation"]])
    centers, result = fit_arrays(
        train,
        validation,
        all_validation,
        (splits["categories"][val_ids], splits["categories"][splits["validation"]]),
        spec,
    )
    name = job_name(spec)
    (RESULTS / "centroids").mkdir(parents=True, exist_ok=True)
    np.save(RESULTS / "centroids" / f"{name}.npy", centers)
    result["centroids_sha256"] = sha(RESULTS / "centroids" / f"{name}.npy")
    write_json(RESULTS / "fits" / f"{name}.json", result)
    print(
        json.dumps(
            {
                "job": name,
                "seconds": result["seconds"],
                "validation_mse": result["validation"]["mse"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    run(json.loads(parser.parse_args().spec))

"""Native CUDA comparison using the same upstream exact-assignment primitive."""

import time

import numpy as np

from .datasets import Dataset


def lloyd_torch(x, initial, iterations: int, chunk_rows: int = 8192, backend_name: str = "native"):
    """Full-batch Lloyd; retain an empty centroid. Uses upstream TorchBackend assignment."""
    import torch
    from faiss.contrib.e_means.torch_backend import TorchBackend, TritonBackend

    backend_class = TorchBackend if backend_name == "native" else TritonBackend
    backend = backend_class(centroid_chunk_size=1024)
    centers = initial.clone()
    objectives = []
    for _ in range(iterations):
        represented, norm = backend.prepare_centroids(centers, torch.float32)
        sums = torch.zeros_like(centers)
        counts = torch.zeros(len(centers), device=x.device)
        objective = torch.zeros((), device=x.device)
        for begin in range(0, len(x), chunk_rows):
            rows = x[begin : begin + chunk_rows]
            distances, labels = backend.assign(rows, represented, norm)
            sums.index_add_(0, labels, rows)
            counts.index_add_(0, labels, torch.ones(len(rows), device=x.device))
            objective += distances.sum()
        centers = torch.where((counts > 0)[:, None], sums / counts.clamp_min(1)[:, None], centers)
        objectives.append(objective)
    return centers, objectives


def gpu_configuration(backend: str = "native") -> dict:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run with scripts/uv-gpu.ps1 and check the driver.")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    properties = torch.cuda.get_device_properties(0)
    return {
        "name": properties.name,
        "total_memory_bytes": properties.total_memory,
        "compute_capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "assignment_backend": backend + ", shared upstream assignment primitive",
        "e_means_class": "faiss.contrib.e_means.QuantizedEmeans(quantizer=None)",
        "precision": "float32, TF32 disabled; no automatic BF16 conversion",
        "lloyd": "local full-batch Lloyd reference with upstream exact assignment",
        "empty_cluster_policy": "Lloyd retains empty centers; e-means uses recorded revival",
        "timing": "CUDA synchronized wall time, data already on GPU; transfers recorded separately",
        "limits": "Windows full-batch reference baseline; not Flash-KMeans. "
        "Does not reproduce paper speed claims. index_add reductions can vary slightly.",
    }


def warmup_gpu(backend: str = "native") -> None:
    import torch
    from faiss.contrib.e_means import QuantizedEmeans

    gpu_configuration(backend)
    x = torch.randn(512, 8, device="cuda")
    QuantizedEmeans(
        8, 4, nepochs=1, quantizer=None, assignment_backend=backend, capture_assignments=False
    ).train(x, init_centroids=x[:4].clone())
    lloyd_torch(x, x[:4].clone(), 1, backend_name=backend)
    torch.cuda.synchronize()


def fit_gpu(
    dataset: Dataset,
    init: np.ndarray,
    seed: int,
    algorithm: str,
    budget: int,
    backend: str = "native",
) -> tuple:
    import torch
    from faiss.contrib.e_means import QuantizedEmeans

    from .experiment import serializable

    torch.manual_seed(seed)
    torch.cuda.synchronize()
    start = time.perf_counter()
    x = torch.from_numpy(dataset.train).cuda()
    initial = torch.from_numpy(init).cuda()
    torch.cuda.synchronize()
    upload = time.perf_counter() - start
    n, d, k = len(x), x.shape[1], dataset.k
    model = None
    if algorithm != "lloyd":
        kwargs = {}
        if algorithm == "emeans_no_revival":
            kwargs["unused_threshold"] = 0.0
        elif algorithm == "emeans_count_revival":
            kwargs["unused_threshold"] = 0.1
        model = QuantizedEmeans(
            d,
            k,
            nepochs=budget,
            seed=seed,
            quantizer=None,
            assignment_backend=backend,
            assignment_chunk_size=8192,
            centroid_chunk_size=1024,
            capture_assignments=False,
            **kwargs,
        )
    torch.cuda.reset_peak_memory_stats()
    base_allocated = torch.cuda.memory_allocated()
    cpu_start, start = time.process_time(), time.perf_counter()
    with torch.inference_mode():
        if model is None:
            centers, objectives = lloyd_torch(x, initial, budget, backend_name=backend)
        else:
            centers, _ = model.train(x, init_centroids=initial)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    cpu_seconds = time.process_time() - cpu_start
    peak = torch.cuda.max_memory_allocated()
    if model is None:
        recipe = {
            "iterations": budget,
            "assignment_backend": backend,
            "dtype": "float32",
            "assignment_chunk_size": 8192,
            "centroid_chunk_size": 1024,
            "empty_cluster_policy": "retain",
            "subsampling": False,
        }
        points, splits = n * budget, 0
        stats = [{"obj": float(item.cpu())} for item in objectives]
    else:
        recipe = {**model.recipe, "unused_threshold_resolved": model._unused_threshold}
        points, splits = sum(recipe["epoch_rows"]), model.n_splits
        stats = model.iteration_stats
    start = time.perf_counter()
    result = centers.detach().cpu().numpy().copy()
    download = time.perf_counter() - start
    return result, {
        "fit_seconds": elapsed,
        "cpu_seconds": cpu_seconds,
        "assigned_training_rows": points,
        "training_distance_candidates": points * k,
        "gpu_peak_allocated_mib": peak / 2**20,
        "gpu_peak_extra_allocated_mib": (peak - base_allocated) / 2**20,
        "upload_seconds": upload,
        "centroid_download_seconds": download,
        "upload_fit_download_seconds": upload + elapsed + download,
        "n_splits": splits,
        "recipe": serializable(recipe),
        "iteration_stats": serializable(stats),
    }

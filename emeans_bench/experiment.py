"""Paired optimizer trials with fixed data, explicit budgets and randomized order."""

import gc
import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import faiss
import numpy as np
import psutil
from faiss.contrib.e_means import NumpyEmeans
from sklearn.cluster import kmeans_plusplus
from threadpoolctl import threadpool_info, threadpool_limits

from .datasets import (
    DATA_SEED,
    Dataset,
    image_datasets,
    save_dataset,
    scale_datasets,
    synthetic_datasets,
)
from .environment import ROOT, capture_sources, environment
from .metrics import evaluate

EPOCHS = [1, 2, 3, 5]
LLOYD_ITERATIONS = [1, 2, 5, 10, 25]


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    return value


class RSSSampler:
    """Sample process RSS; shared-process allocator effects are explicitly disclosed."""

    def __init__(self):
        self.process = psutil.Process()
        self.baseline = self.process.memory_info().rss
        self.peak = self.baseline
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop.wait(0.005):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop.set()
        self.thread.join()


def initialize(dataset: Dataset, seed: int, method: str) -> np.ndarray:
    if method == "random":
        ids = np.random.default_rng(seed).choice(len(dataset.train), dataset.k, replace=False)
        result = dataset.train[ids]
    elif method == "kmeans++":
        result = kmeans_plusplus(dataset.train, n_clusters=dataset.k, random_state=seed)[0]
    elif method == "oracle" and dataset.oracle is not None:
        result = dataset.oracle
    else:
        raise ValueError(f"Invalid initialization {method}")
    return np.ascontiguousarray(result.copy(), dtype=np.float32)


def fit(dataset: Dataset, init: np.ndarray, seed: int, algorithm: str, budget: int) -> tuple:
    d, k, n = dataset.train.shape[1], dataset.k, len(dataset.train)
    if algorithm == "lloyd":
        model = faiss.Kmeans(
            d,
            k,
            niter=budget,
            nredo=1,
            seed=seed,
            gpu=False,
            max_points_per_centroid=n,
            min_points_per_centroid=1,
            verbose=False,
        )
    else:
        kwargs = {}
        if algorithm == "emeans_no_revival":
            kwargs["unused_threshold"] = 0.0
        elif algorithm == "emeans_count_revival":
            kwargs["unused_threshold"] = 0.1
        model = NumpyEmeans(
            d,
            k,
            nepochs=budget,
            seed=seed,
            capture_assignments=False,
            max_points_per_centroid=None,
            **kwargs,
        )
    with RSSSampler() as memory:
        cpu_start, start = time.process_time(), time.perf_counter()
        model.train(dataset.train, init_centroids=init.copy())
        elapsed = time.perf_counter() - start
        cpu_seconds = time.process_time() - cpu_start
    if algorithm == "lloyd":
        recipe = {"iterations": budget, "nredo": 1, "subsampling": False}
        points = n * budget
        splits = sum(s["nsplit"] for s in model.iteration_stats)
    else:
        recipe = {**model.recipe, "unused_threshold_resolved": model._unused_threshold}
        points = sum(recipe["epoch_rows"])
        splits = model.n_splits
    centroids = np.ascontiguousarray(model.centroids.copy(), dtype=np.float32)
    if centroids.shape != (k, d) or not np.isfinite(centroids).all():
        raise RuntimeError("Invalid centroids from upstream algorithm")
    return centroids, {
        "fit_seconds": elapsed,
        "cpu_seconds": cpu_seconds,
        "assigned_training_rows": points,
        "training_distance_candidates": points * k,
        "sampled_peak_rss_mib": memory.peak / 2**20,
        "sampled_rss_increase_mib": (memory.peak - memory.baseline) / 2**20,
        "n_splits": splits,
        "recipe": serializable(recipe),
        "iteration_stats": serializable(model.iteration_stats),
    }


def _warmup() -> None:
    x = np.random.default_rng(0).normal(size=(256, 8)).astype(np.float32)
    NumpyEmeans(8, 4, nepochs=1, capture_assignments=False).train(x, init_centroids=x[:4])
    faiss.Kmeans(8, 4, niter=1, min_points_per_centroid=1).train(x, init_centroids=x[:4])


def run_study(
    output: Path,
    suite: str,
    seeds: int,
    seed_offset: int,
    threads: int,
    initializations: list[str],
    include_oracle: bool,
    resume: bool,
    selected_datasets: list[str] | None = None,
    device: str = "cpu",
    gpu_backend: str = "native",
) -> None:
    output = output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Keep experiment artifacts inside the project")
    if seeds < 1 or threads < 1:
        raise ValueError("seeds and threads must be positive")
    output.mkdir(parents=True, exist_ok=True)
    records_path = output / "runs.jsonl"
    if records_path.exists() and not resume:
        raise FileExistsError("Output already has runs; choose a new directory or use --resume")
    datasets = synthetic_datasets()
    if suite == "scale":
        datasets = scale_datasets()
    if suite == "all":
        datasets += image_datasets()
    elif suite == "smoke":
        datasets = [d for d in datasets if d.name in ["tiny_4d", "rare_isolated_8d"]]
    if selected_datasets:
        datasets = [d for d in datasets if d.name in selected_datasets]
        if not datasets or set(selected_datasets) - {d.name for d in datasets}:
            raise ValueError("Unknown dataset selection")
    config = {
        "schema_version": 1,
        "study_date": "2026-11-21",
        "suite": suite,
        "seeds": list(range(seed_offset, seed_offset + seeds)),
        "threads": threads,
        "initializations": initializations,
        "include_oracle": include_oracle,
        "datasets": [d.name for d in datasets],
        "e_means_epochs": EPOCHS,
        "lloyd_iterations": LLOYD_ITERATIONS,
        "data_seed": DATA_SEED,
        "quality_tolerance_relative": 0.01,
        "silhouette_sample_size": 512,
        "ablations": "no revival at 5 epochs; explicit count revival at 5 epochs for d<=2",
        "timing": "warm training wall and process CPU time; initialization/evaluation excluded",
        "memory": "5ms process RSS samples; shared process, not isolated allocation or GPU memory",
        "normalization": "none synthetic; L2 per vector for pretrained image embeddings",
        "device": device,
    }
    config_path = output / "config.json"
    if device == "cuda":
        config["gpu_backend"] = gpu_backend
    if resume and config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Resume configuration must exactly match the original run")
    else:
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    capture_sources(output)
    existing = set()
    if resume and records_path.exists():
        for line in records_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            existing.add(
                tuple(
                    record[key]
                    for key in ["dataset", "initialization", "seed", "algorithm", "budget"]
                )
            )
    os.environ["OMP_NUM_THREADS"] = str(threads)
    faiss.omp_set_num_threads(threads)
    with threadpool_limits(limits=threads):
        if not (output / "environment.json").exists():
            (output / "environment.json").write_text(
                json.dumps(
                    {
                        **environment(),
                        "threadpools": threadpool_info(),
                        "started_utc": datetime.now(timezone.utc).isoformat(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        _warmup()
        fitter = fit
        if device == "cuda":
            from .gpu import fit_gpu, gpu_configuration, warmup_gpu

            gpu_info = gpu_configuration(gpu_backend)
            (output / "gpu.json").write_text(json.dumps(gpu_info, indent=2), encoding="utf-8")
            warmup_gpu(gpu_backend)
            fitter = partial(fit_gpu, backend=gpu_backend)
        manifests = [save_dataset(d, ROOT / "data" / "prepared") for d in datasets]
        (output / "datasets.json").write_text(json.dumps(manifests, indent=2), encoding="utf-8")
        jobs = []
        for dataset in datasets:
            methods = list(initializations)
            if include_oracle and dataset.name == "rare_isolated_8d":
                methods.append("oracle")
            for method in methods:
                for seed in config["seeds"]:
                    jobs.append((dataset, method, seed))
        np.random.default_rng(DATA_SEED).shuffle(jobs)
        completed = 0
        warmed_gpu_cases = set()
        with records_path.open("a", encoding="utf-8", buffering=1) as stream:
            for dataset, method, seed in jobs:
                start = time.perf_counter()
                init = initialize(dataset, seed, method)
                init_seconds = time.perf_counter() - start
                init_hash = hashlib.sha256(init.tobytes()).hexdigest()
                init_dir = output / "initial_centroids"
                init_dir.mkdir(exist_ok=True)
                np.save(init_dir / f"{dataset.name}_{method}_{seed}.npy", init)
                variants = [("lloyd", n) for n in LLOYD_ITERATIONS]
                variants += [("emeans", n) for n in EPOCHS]
                variants += [("emeans_no_revival", 5)]
                if dataset.train.shape[1] <= 2:
                    variants += [("emeans_count_revival", 5)]
                np.random.default_rng(seed + DATA_SEED).shuffle(variants)
                for algorithm, budget in variants:
                    key = dataset.name, method, seed, algorithm, budget
                    if key in existing:
                        continue
                    gc.collect()
                    warmup_seconds = 0.0
                    warmup_key = dataset.name, algorithm, budget
                    if device == "cuda" and warmup_key not in warmed_gpu_cases:
                        warmup_start = time.perf_counter()
                        fitter(dataset, init, seed, algorithm, budget)
                        warmup_seconds = time.perf_counter() - warmup_start
                        warmed_gpu_cases.add(warmup_key)
                    centroids, stats = fitter(dataset, init, seed, algorithm, budget)
                    start = time.perf_counter()
                    quality = evaluate(dataset, centroids)
                    evaluation_seconds = time.perf_counter() - start
                    record = serializable(
                        {
                            "dataset": dataset.name,
                            "initialization": method,
                            "seed": seed,
                            "algorithm": algorithm,
                            "budget": budget,
                            "k": dataset.k,
                            "n_train": len(dataset.train),
                            "dimension": dataset.train.shape[1],
                            "device": device,
                            "initial_centroids_sha256": init_hash,
                            "initialization_seconds": init_seconds,
                            "evaluation_seconds": evaluation_seconds,
                            "excluded_warmup_seconds": warmup_seconds,
                            "initialization_plus_fit_seconds": init_seconds + stats["fit_seconds"],
                            "centroids_sha256": hashlib.sha256(centroids.tobytes()).hexdigest(),
                            **stats,
                            **quality,
                        }
                    )
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                    completed += 1
                print(f"[{completed} new fits] {dataset.name}, {method}, seed={seed}", flush=True)
    print(f"Completed study: {output}", flush=True)

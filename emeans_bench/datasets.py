"""Fixed data draws; experiment seeds control optimization, never the test data."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .environment import ROOT, sha256

DATA_SEED = 20261121


@dataclass
class Dataset:
    name: str
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    y_train: np.ndarray
    y_validation: np.ndarray
    y_test: np.ndarray
    k: int
    metadata: dict
    oracle: np.ndarray | None = None


def _float32(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32)


def _mixture(name: str, n: int, d: int, k: int, kind: str) -> Dataset:
    rng = np.random.default_rng(DATA_SEED)
    centers = rng.normal(size=(k, d)) * (4 if kind != "overlap" else 1.2)
    weights = np.ones(k) / k
    if kind == "rare":
        # 0.6% < the count-only revival cutoff 0.1/k = 1.25% for k=8.
        weights = np.array([(1 - 0.006) / (k - 1)] * (k - 1) + [0.006])
        centers *= 2
        direction = rng.normal(size=d)
        centers[-1] = 40 * direction / np.linalg.norm(direction)
    scales = np.ones((k, d))
    if kind == "overlap":
        scales = np.exp(rng.uniform(-1, 1.3, size=(k, d)))

    def sample(count: int) -> tuple[np.ndarray, np.ndarray]:
        # Fixed counts make even the rare group present in every independent split.
        counts = np.floor(weights * count).astype(int)
        counts[0] += count - counts.sum()
        labels = np.repeat(np.arange(k), counts)
        values = centers[labels] + rng.normal(size=(count, d)) * scales[labels]
        order = rng.permutation(count)
        return _float32(values[order]), labels[order]

    train, yt = sample(n)
    validation, yv = sample(max(2000, n // 4))
    test, ys = sample(max(2000, n // 4))
    return Dataset(
        name,
        train,
        validation,
        test,
        yt,
        yv,
        ys,
        k,
        {
            "source": "synthetic Gaussian mixture",
            "data_seed": DATA_SEED,
            "kind": kind,
            "weights": weights.tolist(),
            "rare_classes": [k - 1] if kind == "rare" else [],
        },
        _float32(centers),
    )


def synthetic_datasets() -> list[Dataset]:
    return [
        _mixture("balanced_32d", 20000, 32, 32, "balanced"),
        _mixture("overlap_anisotropic_32d", 20000, 32, 16, "overlap"),
        _mixture("rare_isolated_8d", 20000, 8, 8, "rare"),
        _mixture("low_dimensional_2d", 10000, 2, 8, "overlap"),
        _mixture("tiny_4d", 240, 4, 6, "balanced"),
        _mixture("embedding_like_64d", 30000, 64, 64, "overlap"),
    ]


def scale_datasets() -> list[Dataset]:
    """A separate throughput extension, fixed before running it; fits a 6 GB GPU."""
    return [_mixture("scale_128d", 100000, 128, 512, "overlap")]


def image_datasets(path: Path | None = None) -> list[Dataset]:
    path = path or ROOT / "data" / "cifar10_resnet18.npz"
    with np.load(path, allow_pickle=False) as data:
        train, validation, test = (data[key].copy() for key in ["train", "validation", "test"])
        yt, yv, ys = (data[key].copy() for key in ["y_train", "y_validation", "y_test"])
    metadata_path = path.with_suffix(".json")
    provenance = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata = {
        "source": "CIFAR-10, ImageNet-pretrained ResNet-18 avgpool embeddings",
        "embedding_file": str(path.relative_to(ROOT)),
        "sha256": sha256(path),
        "provenance": provenance,
        "rare_classes": [],
    }
    balanced = Dataset("cifar10_resnet18", train, validation, test, yt, yv, ys, 10, metadata)
    rng = np.random.default_rng(DATA_SEED)

    # The same fixed exponential class prior is applied independently to all splits.
    def tail(x: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        maximum = min(np.bincount(labels))
        counts = np.maximum(1, (maximum * 100.0 ** (-np.arange(10) / 9)).astype(int))
        ids = np.concatenate(
            [
                rng.choice(np.flatnonzero(labels == c), m, replace=False)
                for c, m in enumerate(counts)
            ]
        )
        rng.shuffle(ids)
        return _float32(x[ids]), labels[ids]

    tx, ty = tail(train, yt)
    vx, vy = tail(validation, yv)
    sx, sy = tail(test, ys)
    tail_metadata = {**metadata, "prior": "exponential 100:1", "rare_classes": [8, 9]}
    imbalanced = Dataset("cifar10_resnet18_longtail", tx, vx, sx, ty, vy, sy, 10, tail_metadata)
    # Balanced evaluation isolates rare-class coverage from a change in evaluation priors.
    balanced_test = Dataset(
        "cifar10_resnet18_longtail_balanced_test",
        tx,
        vx,
        test,
        ty,
        vy,
        ys,
        10,
        {**tail_metadata, "test_prior": "balanced"},
    )
    return [balanced, imbalanced, balanced_test]


def save_dataset(dataset: Dataset, directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{dataset.name}.npz"
    np.savez_compressed(
        path,
        train=dataset.train,
        validation=dataset.validation,
        test=dataset.test,
        y_train=dataset.y_train,
        y_validation=dataset.y_validation,
        y_test=dataset.y_test,
    )
    return {
        "name": dataset.name,
        "k": dataset.k,
        "dimension": dataset.train.shape[1],
        "train_rows": len(dataset.train),
        "validation_rows": len(dataset.validation),
        "test_rows": len(dataset.test),
        "train_class_counts": np.bincount(dataset.y_train).tolist(),
        "sha256": sha256(path),
        "file": str(path.relative_to(ROOT)),
        **dataset.metadata,
    }

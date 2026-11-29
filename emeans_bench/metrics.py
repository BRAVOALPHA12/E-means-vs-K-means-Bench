"""Common, post-training evaluation for every algorithm."""

import faiss
import numpy as np
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from .datasets import Dataset


def assign(x: np.ndarray, centroids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    index = faiss.IndexFlatL2(x.shape[1])
    index.add(np.ascontiguousarray(centroids, dtype=np.float32))
    labels = index.search(x, 1)[1].ravel()
    # Accumulate residuals in float64 instead of trusting cancellation-prone GEMM distances.
    residual = x.astype(np.float64) - centroids[labels].astype(np.float64)
    squared = np.einsum("ij,ij->i", residual, residual)
    return squared, labels


def evaluate(dataset: Dataset, centroids: np.ndarray) -> dict:
    train_distances, train_labels = assign(dataset.train, centroids)
    val_distances, _ = assign(dataset.validation, centroids)
    test_distances, labels = assign(dataset.test, centroids)
    classes = np.unique(dataset.y_train)
    mapping = np.full(dataset.k, -1, dtype=np.int64)
    for cluster in range(dataset.k):
        members = dataset.y_train[train_labels == cluster]
        if len(members):
            mapping[cluster] = np.bincount(members).argmax()
    predicted_classes = mapping[labels]
    recalls, per_class_mse = {}, {}
    for label in classes:
        mask = dataset.y_test == label
        if mask.any():
            recalls[str(label)] = float(np.mean(predicted_classes[mask] == label))
            per_class_mse[str(label)] = float(test_distances[mask].mean())
    rare = [str(c) for c in dataset.metadata.get("rare_classes", []) if str(c) in recalls]
    counts = np.bincount(labels, minlength=dataset.k)
    # The silhouette subset is fixed across algorithms and optimization seeds.
    sample = np.random.default_rng(314159).choice(len(labels), min(512, len(labels)), replace=False)
    sample_labels = labels[sample]
    silhouette = None
    if 1 < len(np.unique(sample_labels)) < len(sample):
        silhouette = float(silhouette_score(dataset.test[sample], sample_labels))
    result = {
        "train_mse": float(train_distances.mean()),
        "validation_mse": float(val_distances.mean()),
        "test_mse": float(test_distances.mean()),
        "test_error_p95": float(np.quantile(test_distances, 0.95)),
        "ari": float(adjusted_rand_score(dataset.y_test, labels)),
        "ami": float(adjusted_mutual_info_score(dataset.y_test, labels)),
        "nmi": float(normalized_mutual_info_score(dataset.y_test, labels)),
        "silhouette_512": silhouette,
        "accuracy_train_majority_mapping": float(np.mean(predicted_classes == dataset.y_test)),
        "macro_f1_train_majority_mapping": float(
            f1_score(
                dataset.y_test, predicted_classes, labels=classes, average="macro", zero_division=0
            )
        ),
        "balanced_accuracy_train_majority_mapping": float(np.mean(list(recalls.values()))),
        "per_class_recall": recalls,
        "per_class_mse": per_class_mse,
        "macro_class_mse": float(np.mean(list(per_class_mse.values()))),
        "rare_recall": float(np.mean([recalls[c] for c in rare])) if rare else None,
        "rare_mse": float(np.mean([per_class_mse[c] for c in rare])) if rare else None,
        "empty_clusters_test": int(np.count_nonzero(counts == 0)),
        "cluster_size_imbalance": float(
            dataset.k * np.sum(counts.astype(float) ** 2) / len(labels) ** 2
        ),
    }
    if dataset.oracle is not None and rare:
        result["nearest_centroid_to_rare_mean"] = float(
            min(np.linalg.norm(centroids - dataset.oracle[int(c)], axis=1).min() for c in rare)
        )
    return result

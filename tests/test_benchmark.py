import numpy as np
import pytest

from emeans_bench.datasets import Dataset, synthetic_datasets
from emeans_bench.experiment import fit, initialize
from emeans_bench.metrics import assign, evaluate
from emeans_bench.report import bootstrap_median, paired_summary, validation_target_summary


def test_assignment_loss_uses_final_centroids_and_float64_residuals():
    x = np.array([[0, 0], [2, 0], [10, 0]], dtype=np.float32)
    centers = np.array([[1, 0], [10, 0]], dtype=np.float32)
    distance, labels = assign(x, centers)
    np.testing.assert_array_equal(labels, [0, 0, 1])
    np.testing.assert_allclose(distance, [1, 1, 0])
    assert distance.dtype == np.float64


def test_class_mapping_does_not_learn_from_test_labels():
    x = np.array([[0, 0], [0.1, 0], [10, 0], [10.1, 0]], dtype=np.float32)
    y = np.array([0, 0, 1, 1])
    dataset = Dataset("mapping", x, x, x, y, y, 1 - y, 2, {"rare_classes": [1]})
    result = evaluate(dataset, np.array([[0, 0], [10, 0]], dtype=np.float32))
    assert result["accuracy_train_majority_mapping"] == 0
    assert result["rare_recall"] == 0


def test_shared_starts_are_immutable_and_full_data_budget_is_recorded():
    import faiss

    faiss.omp_set_num_threads(1)
    data = next(d for d in synthetic_datasets() if d.name == "rare_isolated_8d")
    start = initialize(data, 0, "oracle")
    saved = start.copy()
    for algorithm in ["lloyd", "emeans", "emeans_no_revival"]:
        centers, stats = fit(data, start, 0, algorithm, 5)
        np.testing.assert_array_equal(start, saved)
        assert stats["assigned_training_rows"] == len(data.train) * 5
        assert centers.shape == start.shape
    centers, _ = fit(data, start, 0, "lloyd", 25)
    assert evaluate(data, centers)["rare_recall"] == 1


def _row(algorithm, budget, seed=0, **kwargs):
    return {
        "dataset": "x",
        "initialization": "random",
        "seed": seed,
        "algorithm": algorithm,
        "budget": budget,
        "initial_centroids_sha256": "same",
        "fit_seconds": 1,
        "cpu_seconds": 1,
        "initialization_plus_fit_seconds": 1,
        "test_mse": 1,
        "validation_mse": 1,
        "ari": 1,
        "macro_f1_train_majority_mapping": 1,
        "rare_recall": None,
        **kwargs,
    }


def test_target_selection_uses_validation_and_preserves_unreached_cases():
    rows = [
        _row("lloyd", 25),
        _row("emeans", 1, test_mse=0.01, validation_mse=2),
        _row("emeans", 5, test_mse=3, validation_mse=1),
        _row("lloyd", 25, seed=1),
        _row("emeans", 5, seed=1, validation_mse=2),
    ]
    targets = validation_target_summary(rows)
    assert targets[0]["selected_epochs"] == 5
    assert targets[0]["selected_test_mse_ratio"] == 3
    assert targets[1]["reached"] is False
    assert targets[1]["selected_fit_seconds"] is None


def test_pairing_rejects_mismatched_initial_centroids():
    with pytest.raises(ValueError, match="different starting"):
        paired_summary(
            [_row("lloyd", 25), _row("emeans", 5, initial_centroids_sha256="different")],
            ("emeans", 5),
            ("lloyd", 25),
        )


def test_bootstrap_is_reproducible():
    assert bootstrap_median([1, 2, 3]) == bootstrap_median([1, 2, 3])
    assert bootstrap_median([2, 2, 2])["ci_low"] == 2


def test_torch_lloyd_matches_exact_cluster_means_and_decreases_loss():
    import torch

    from emeans_bench.gpu import lloyd_torch

    torch.set_num_threads(1)
    x = torch.tensor([[0.0, 0.0], [2.0, 0.0], [10.0, 0.0], [12.0, 0.0]])
    centers, objectives = lloyd_torch(x, torch.tensor([[0.0, 0.0], [10.0, 0.0]]), 3, chunk_rows=2)
    np.testing.assert_allclose(centers.numpy(), [[1, 0], [11, 0]])
    losses = np.array([float(o) for o in objectives])
    assert np.all(np.diff(losses) <= 1e-6)


def test_representative_selection_is_unique_exact_budget_and_has_no_label_input():
    from emeans_bench.curation import representative_indices

    x = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [11.0, 0.0]], dtype=np.float32)
    centers = np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0]], dtype=np.float32)
    ids = representative_indices(x, centers, 3, seed=0)
    assert len(np.unique(ids)) == 3
    assert {0, 2}.issubset(set(ids))

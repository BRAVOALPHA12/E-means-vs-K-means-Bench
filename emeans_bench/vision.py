"""Extract actual pretrained image embeddings; clustering time excludes extraction."""

import json
import time

import numpy as np

from .datasets import DATA_SEED
from .environment import ROOT, sha256


def prepare_images(train_per_class: int = 500, eval_per_class: int = 200, threads: int = 4) -> None:
    import torch
    import torchvision
    from torch.utils.data import DataLoader, Subset
    from torchvision.datasets import CIFAR10
    from torchvision.models import ResNet18_Weights, resnet18

    torch.set_num_threads(threads)
    torch.manual_seed(DATA_SEED)
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    transform = weights.transforms()
    data_root = ROOT / "data" / "raw"
    training = CIFAR10(str(data_root), train=True, download=True, transform=transform)
    testing = CIFAR10(str(data_root), train=False, download=True, transform=transform)
    if train_per_class > 5000 or eval_per_class * 2 > 1000:
        raise ValueError("Requested more rows per class than the official disjoint splits contain")
    rng = np.random.default_rng(DATA_SEED)

    def balanced_ids(labels: list[int], count: int) -> np.ndarray:
        values = np.asarray(labels)
        return np.concatenate(
            [rng.permutation(np.flatnonzero(values == c))[:count] for c in range(10)]
        )

    train_ids = balanced_ids(training.targets, train_per_class)
    eval_ids = balanced_ids(testing.targets, 2 * eval_per_class).reshape(10, -1)
    validation_ids = eval_ids[:, :eval_per_class].ravel()
    test_ids = eval_ids[:, eval_per_class:].ravel()
    assert not np.intersect1d(validation_ids, test_ids).size
    outputs = {}
    start = time.perf_counter()
    for split, source, ids in [
        ("train", training, train_ids),
        ("validation", testing, validation_ids),
        ("test", testing, test_ids),
    ]:
        loader = DataLoader(
            Subset(source, ids.tolist()), batch_size=64, shuffle=False, num_workers=0
        )
        features, labels = [], []
        with torch.inference_mode():
            for batch, target in loader:
                embedding = model(batch)
                embedding = torch.nn.functional.normalize(embedding, dim=1)
                features.append(embedding.numpy())
                labels.append(target.numpy())
        outputs[split] = np.ascontiguousarray(np.concatenate(features), dtype=np.float32)
        outputs[f"y_{split}"] = np.concatenate(labels)
        outputs[f"{split}_indices"] = ids
        print(f"Extracted {split}: {outputs[split].shape}", flush=True)
    path = ROOT / "data" / "cifar10_resnet18.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **outputs)
    checkpoint = ROOT / ".cache" / "torch" / "hub" / "checkpoints" / "resnet18-f37072fd.pth"
    metadata = {
        "data_seed": DATA_SEED,
        "dataset": "CIFAR-10 official train/test splits",
        "dataset_url": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "model": "torchvision ResNet18_Weights.IMAGENET1K_V1, classifier removed",
        "weights_url": weights.url,
        "weights_sha256": sha256(checkpoint),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "transform": str(transform),
        "feature_dimension": 512,
        "normalization": "per-vector L2; Euclidean clustering with unconstrained centroids",
        "clustering_labels_used_for": "stratified sampling and evaluation only",
        "embedding_device": "cpu",
        "embedding_threads": threads,
        "extraction_seconds": time.perf_counter() - start,
        "embedding_sha256": sha256(path),
        "split_sizes": {s: len(outputs[s]) for s in ["train", "validation", "test"]},
    }
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {path}", flush=True)

"""Small synthetic integration data; never reported as real-world evidence."""

import numpy as np
from common import DATA, PLAN, ROOT, canonical_dataset, save_arrays, sha, write


def prepare():
    rng = np.random.default_rng(918)
    for dataset in PLAN["datasets"]:
        sizes = {
            "fit": 1024,
            "validation": 128,
            "clustering_test": 128,
            "calibration": 32,
            "evaluation": 64,
            "gallery": 512,
        }
        roles, offset = {}, 0
        for role, size in sizes.items():
            roles[role] = np.arange(offset, offset + size)
            offset += size
        labels = np.arange(offset) % 64
        if dataset.startswith("sop"):
            labels[roles["clustering_test"]] = 100 + np.arange(128) % 32
            labels[roles["calibration"]] = np.arange(1000, 1032)
            labels[roles["evaluation"]] = np.arange(1032, 1096)
            labels[roles["gallery"]] = 1000 + np.arange(512) % 96
        else:
            labels %= 16
        split = {**roles, "labels": labels, "categories": labels % 12}
        save_arrays(DATA / dataset / "splits.npz", **split)
        write(
            DATA / dataset / "split_manifest.json",
            {"split_sha256": sha(DATA / dataset / "splits.npz"), "synthetic_fixture": True},
        )
        write(DATA / dataset / "catalog.json", {"synthetic_fixture": True, "paths": []})
        for encoder, settings in PLAN["encoders"].items():
            dimension = settings["dimension"]
            centers = rng.normal(size=(32, dimension))
            vectors = centers[labels % 32] + rng.normal(scale=0.2, size=(offset, dimension))
            vectors = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)
            path = DATA / "features" / f"{canonical_dataset(dataset)}_{encoder}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, vectors)
            write(
                path.with_suffix(".json"),
                {
                    "status": "ready",
                    "path": path.relative_to(ROOT).as_posix(),
                    "features_sha256": sha(path),
                    "synthetic_fixture": True,
                    "split_sha256": sha(DATA / dataset / "splits.npz"),
                },
            )
    write(DATA / "assets/receipt.json", {"synthetic_fixture": True, "assets": {}})

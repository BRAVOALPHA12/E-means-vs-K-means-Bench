"""Resumable GPU embedding extraction with frozen, cached ImageNet weights."""

import json
import time

import numpy as np
from study_common import (
    DATA,
    FEATURES,
    PLAN,
    ROOT,
    gpu_setup,
    make_splits,
    records,
    sha,
    utc,
    write_json,
)


class ProductImages:
    def __init__(self, directory, rows, transform, start=0):
        self.directory, self.rows, self.transform, self.start = directory, rows, transform, start

    def __len__(self):
        return len(self.rows) - self.start

    def __getitem__(self, index):
        from PIL import Image

        with Image.open(self.directory / self.rows[index + self.start][3]) as image:
            return self.transform(image.convert("RGB"))


def extract():
    import torchvision
    from torch.utils.data import DataLoader
    from torchvision.models import ResNet18_Weights, resnet18

    torch = gpu_setup()
    directory, rows = records()
    weights = ResNet18_Weights.IMAGENET1K_V1
    checkpoint = ROOT / ".cache" / "torch" / "hub" / "checkpoints" / "resnet18-f37072fd.pth"
    if not checkpoint.exists():
        raise RuntimeError("Expected project-local cached ResNet18 weights; no implicit download")
    identity = {
        "model": PLAN["embedding_model"],
        "weights_sha256": sha(checkpoint),
        "dataset_receipt_sha256": sha(DATA / "dataset_ready.json"),
        "precision": PLAN["embedding_precision"],
        "dimension": 512,
        "transform": str(weights.transforms()),
        "rows": len(rows),
    }
    metadata_path = DATA / "features_metadata.json"
    progress_path = DATA / "embedding_status.json"
    start_row = 0
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["identity"] != identity or sha(FEATURES) != metadata["features_sha256"]:
            raise RuntimeError("Completed feature cache identity/hash mismatch")
        if sha(DATA / "splits.npz") != metadata["splits_sha256"]:
            raise RuntimeError("Split cache hash mismatch")
        print("Completed embedding cache verified.", flush=True)
        return
    if progress_path.exists():
        previous = json.loads(progress_path.read_text(encoding="utf-8"))
        if previous["identity"] != identity:
            raise RuntimeError("Partial feature cache identity mismatch")
        start_row = previous["completed_rows"]
    features = np.lib.format.open_memmap(
        FEATURES, mode="r+" if FEATURES.exists() else "w+", dtype=np.float32, shape=(len(rows), 512)
    )
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model = model.eval().cuda()
    loader = DataLoader(
        ProductImages(directory, rows, weights.transforms(), start_row),
        batch_size=PLAN["embedding_batch_size"],
        shuffle=False,
        num_workers=PLAN["embedding_workers"],
        pin_memory=True,
    )
    started, completed = time.perf_counter(), start_row
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            embedding = torch.nn.functional.normalize(model(batch.cuda(non_blocking=True)), dim=1)
            output = embedding.cpu().numpy()
            if not np.isfinite(output).all() or not np.allclose(
                np.linalg.norm(output, axis=1), 1, atol=1e-5
            ):
                raise RuntimeError("Nonfinite or unnormalized image embedding")
            features[completed : completed + len(output)] = output
            completed += len(output)
            if batch_index % 10 == 0 or completed == len(rows):
                features.flush()
                elapsed = time.perf_counter() - started
                speed = (completed - start_row) / max(elapsed, 1e-6)
                state = {
                    "status": "extracting",
                    "identity": identity,
                    "completed_rows": completed,
                    "total_rows": len(rows),
                    "updated_utc": utc(),
                    "images_per_second": speed,
                    "estimated_remaining_seconds": (len(rows) - completed) / max(speed, 1e-6),
                }
                write_json(progress_path, state)
                print(f"Embeddings: {completed}/{len(rows)}, {speed:.1f} images/s", flush=True)
    splits = make_splits(rows)
    np.savez_compressed(DATA / "splits.npz", **splits)
    write_json(
        DATA / "split_manifest.json",
        {
            "plan_sha256": sha(
                __import__("pathlib").Path(__file__).parent / "comparison_plan.json"
            ),
            "split_sizes": {
                key: len(value)
                for key, value in splits.items()
                if key not in {"products", "categories"}
            },
            "disjoint_fit_validation": True,
            "disjoint_query_gallery": True,
            "disjoint_training_evaluation_product_classes": True,
            "query_gallery_policy": (
                "one query per 3000 seeded test products; all remaining test images are gallery"
            ),
            "rare_superclass": PLAN["rare_superclass"],
            "retained_rare_fraction": PLAN["rare_training_fraction"],
            "metadata_sha256": {
                name: sha(directory / name) for name in ["Ebay_train.txt", "Ebay_test.txt"]
            },
        },
    )
    metadata = {
        "status": "ready",
        "identity": identity,
        "ready_utc": utc(),
        "features_sha256": sha(FEATURES),
        "splits_sha256": sha(DATA / "splits.npz"),
        "extraction_seconds_this_session": time.perf_counter() - started,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "device": torch.cuda.get_device_name(0),
        "normalization": "L2 unit vectors",
        "limitation": "ImageNet feature extractor, not trained for product identity retrieval",
    }
    write_json(metadata_path, metadata)
    write_json(progress_path, {**metadata, "completed_rows": completed, "total_rows": len(rows)})
    print("Embedding extraction and disjoint split validation complete.", flush=True)


if __name__ == "__main__":
    extract()

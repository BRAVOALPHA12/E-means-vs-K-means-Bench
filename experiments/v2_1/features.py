"""Frozen encoder loading, explicit preprocessing and resumable local feature caches."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from common import DATA, PLAN, ROOT, SOP_DATA, budget_guard, read, sha, write


class Images:
    def __init__(self, catalog, transform, begin=0):
        self.root, self.paths = Path(catalog["image_root"]), catalog["paths"]
        self.transform, self.begin = transform, begin

    def __len__(self):
        return len(self.paths) - self.begin

    def __getitem__(self, position):
        from PIL import Image

        with Image.open(self.root / self.paths[self.begin + position]) as image:
            return self.transform(image.convert("RGB"))


def load_encoder(encoder):
    import torch
    from torchvision import transforms
    from torchvision.models import ResNet18_Weights, resnet18

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if encoder == "resnet18":
        weights = ROOT / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
        if not weights.exists():
            raise RuntimeError("The existing project-local ResNet18 checkpoint is required")
        model = resnet18(weights=None)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        model.fc = torch.nn.Identity()
        transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
        identity = {"weights_sha256": sha(weights)}
    else:
        record = read(DATA / "assets/receipt.json")["assets"]["dinov2"]
        if record["revision"] != PLAN["encoders"][encoder]["revision"]:
            raise ValueError("DINOv2 revision mismatch")
        weights = Path(record["weights_path"])
        if sha(weights) != record["weights_sha256"]:
            raise ValueError("DINOv2 checkpoint bytes changed")
        source = record["source_directory"]
        for relative, digest in record["source_files_sha256"].items():
            if sha(Path(source) / relative) != digest:
                raise ValueError("Pinned DINOv2 source changed: " + relative)
        if source not in sys.path:
            sys.path.insert(0, source)
        os.environ["XFORMERS_DISABLED"] = "1"
        from dinov2.hub.backbones import dinov2_vits14

        model = dinov2_vits14(pretrained=False)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        transform = transforms.Compose(
            [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        identity = {
            "weights_sha256": record["weights_sha256"],
            "source_revision": record["revision"],
            "source_zip_sha256": record["source_zip_sha256"],
            "optional_xformers": "disabled",
        }
    model = model.eval().cuda()
    return (
        model,
        transform,
        {
            **identity,
            "encoder": encoder,
            "transform": str(transform),
            "output_dimension": PLAN["encoders"][encoder]["dimension"],
            "embedding_precision": PLAN["embedding_precision"],
        },
    )


def prepare_one(dataset, encoder):
    budget_guard()
    import torch
    from torch.utils.data import DataLoader

    path = DATA / "features" / f"{dataset}_{encoder}.npy"
    metadata = path.with_suffix(".json")
    split_meta = read(DATA / dataset / "split_manifest.json")
    if dataset == "sop" and encoder == "resnet18":
        old = read(SOP_DATA / "features_metadata.json")
        source = SOP_DATA / "resnet18_features.npy"
        if sha(source) != old["features_sha256"]:
            raise ValueError("Existing SOP ResNet18 features changed")
        write(
            metadata,
            {
                "status": "ready",
                "path": source.relative_to(ROOT).as_posix(),
                "features_sha256": old["features_sha256"],
                "dimension": 512,
                "reused_features_only": True,
                "historical_fit_times_reused": False,
                "split_sha256": split_meta["split_sha256"],
                "identity": old["identity"],
            },
        )
        return
    catalog_path = DATA / dataset / "catalog.json"
    catalog = read(catalog_path)
    model, transform, encoder_identity = load_encoder(encoder)
    identity = {"dataset": dataset, "catalog_sha256": sha(catalog_path), **encoder_identity}
    if metadata.exists():
        previous = read(metadata)
        if (
            previous["identity"] != identity
            or sha(path) != previous["features_sha256"]
            or previous["split_sha256"] != split_meta["split_sha256"]
        ):
            raise ValueError("Completed embedding cache identity mismatch")
        return
    progress = path.with_suffix(".progress.json")
    begin = 0
    if progress.exists():
        state = read(progress)
        if state["identity"] != identity:
            raise ValueError("Partial embedding cache identity mismatch")
        begin = state["completed_rows"]
    path.parent.mkdir(parents=True, exist_ok=True)
    n, dimension = len(catalog["paths"]), identity["output_dimension"]
    values = np.lib.format.open_memmap(
        path, mode="r+" if path.exists() else "w+", dtype=np.float32, shape=(n, dimension)
    )
    loader = DataLoader(
        Images(catalog, transform, begin),
        batch_size=PLAN["embedding_batch_size"][encoder],
        num_workers=PLAN["embedding_workers"],
        shuffle=False,
        pin_memory=True,
    )
    completed = begin
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            output = model(batch.cuda(non_blocking=True))
            output = torch.nn.functional.normalize(output.float(), dim=1).cpu().numpy()
            if output.shape[1] != dimension or not np.isfinite(output).all():
                raise ValueError("Invalid encoder output")
            if not np.allclose(np.linalg.norm(output, axis=1), 1, atol=1e-5):
                raise ValueError("Features are not unit normalized")
            values[completed : completed + len(output)] = output
            completed += len(output)
            if index % 10 == 0 or completed == n:
                values.flush()
                write(
                    progress,
                    {
                        "status": "extracting",
                        "identity": identity,
                        "completed_rows": completed,
                        "total_rows": n,
                    },
                )
    write(
        metadata,
        {
            "status": "ready",
            "path": path.relative_to(ROOT).as_posix(),
            "features_sha256": sha(path),
            "dimension": dimension,
            "identity": identity,
            "split_sha256": split_meta["split_sha256"],
            "rows": n,
            "batch_size": PLAN["embedding_batch_size"][encoder],
            "historical_fit_times_reused": False,
        },
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(PLAN["datasets"]), required=True)
    parser.add_argument("--encoder", choices=list(PLAN["encoders"]), required=True)
    args = parser.parse_args()
    prepare_one(args.dataset, args.encoder)

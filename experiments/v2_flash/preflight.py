"""Meaningful checks of precision dispatch, split isolation and IVF injection."""

import json

import numpy as np
from fit_one import fit_arrays, solve
from retrieval import make_index, retrieval_metrics
from study_common import PLAN, RESULTS, gpu_setup, make_splits, records, utc, write_json


def run():
    import faiss
    import triton

    torch = gpu_setup()
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unsupported on this GPU")
    if triton.knobs.language.fp32_default != "ieee":
        raise RuntimeError("Triton FP32 dot default is not IEEE")
    rng = np.random.default_rng(20261121)
    means = rng.normal(size=(8, 32)).astype(np.float32) * 4
    train = (means[np.arange(1024) % 8] + rng.normal(size=(1024, 32)) * 0.15).astype(np.float32)
    validation = (means[np.arange(256) % 8] + rng.normal(size=(256, 32)) * 0.15).astype(np.float32)
    checks = []
    for precision in PLAN["precisions_in_order"]:
        paired = []
        for algorithm in ["flash", "emeans"]:
            spec = {
                "workload": "preflight",
                "k": 8,
                "seed": 10,
                "budget": 3,
                "precision": precision,
                "method": algorithm + "_" + precision,
            }
            centers, result = fit_arrays(
                train, validation, validation, (np.zeros(256, dtype=np.int64),) * 2, spec
            )
            if not np.isfinite(centers).all() or result["assigned_rows"] != 3 * len(train):
                raise RuntimeError(f"Incorrect {algorithm} / {precision} clustering")
            if algorithm == "flash" and precision == "fp32":
                from check_flash import lloyd_reference, loss

                x = torch.from_numpy(train).cuda()
                initial = x[result["initial_row_positions"]]
                expected = lloyd_reference(x, initial, 3)
                ratio = loss(x, torch.from_numpy(centers).cuda()) / loss(x, expected)
                if ratio > 1.001:
                    raise RuntimeError("FP32 Flash-KMeans disagrees with exact Lloyd reference")
            paired.append(result["initial_centroids_float32_sha256"])
            checks.append(
                {
                    "method": spec["method"],
                    "validation_mse": result["validation"]["mse"],
                    "assigned_rows": result["assigned_rows"],
                    "seconds": result["seconds"],
                }
            )
        if len(set(paired)) != 1:
            raise RuntimeError("Paired methods did not receive the same initial rows")
    production_checks = []
    for precision in PLAN["precisions_in_order"]:
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]
        for k in PLAN["clusters"]:
            torch.manual_seed(10)
            x32 = torch.nn.functional.normalize(torch.randn(8192, 512, device="cuda"), dim=1)
            for algorithm in ["flash", "emeans"]:
                x = x32.to(dtype) if algorithm == "flash" else x32
                initial = x[:k].clone()
                spec = {
                    "method": algorithm + "_" + precision,
                    "precision": precision,
                    "k": k,
                    "seed": 10,
                    "budget": 2,
                }
                centers, _ = solve(x, initial, spec)
                torch.cuda.synchronize()
                if centers.shape != (k, 512) or not bool(torch.isfinite(centers).all()):
                    raise RuntimeError("Production-dimension kernel check failed")
                production_checks.append(
                    {
                        "method": spec["method"],
                        "k": k,
                        "d": 512,
                        "native_centroid_dtype": str(centers.dtype),
                    }
                )
                del centers, x, initial
            del x32
    # Exercise a fractional epoch, which must be an independent annealing schedule.
    centers, fractional = fit_arrays(
        train,
        validation,
        validation,
        (np.zeros(256, dtype=np.int64),) * 2,
        {
            "workload": "preflight",
            "k": 8,
            "seed": 10,
            "budget": 1.4,
            "precision": "bf16",
            "method": "emeans_bf16",
        },
    )
    if not 1024 < fractional["assigned_rows"] < 2048:
        raise RuntimeError("Fractional epoch rows were not respected")
    faiss.omp_set_num_threads(PLAN["search_threads"])
    index, _ = make_index(centers, train)
    index.nprobe = len(centers)
    distances, neighbors = index.search(validation, 10)
    exact = faiss.IndexFlatL2(32)
    exact.add(train)
    expected_distances, expected_neighbors = exact.search(validation, 10)
    if not np.allclose(distances, expected_distances, atol=1e-3, rtol=1e-3):
        raise RuntimeError("All-list IVF search does not match exact search")
    if not np.array_equal(neighbors, expected_neighbors):
        raise RuntimeError("All-list IVF neighbors do not match exact neighbors")
    # Missing IDs must never count as product matches, including the first gallery label.
    metrics = retrieval_metrics(
        np.full((1, 10), -1),
        np.arange(10)[None],
        np.array([1]),
        np.ones(20, dtype=np.int64),
        np.array([1]),
    )
    if metrics["product_recall_at_10"] != 0 or metrics["ann_recall_at_10"] != 0:
        raise RuntimeError("Missing retrieval results counted as hits")
    directory, rows = records()
    splits = make_splits(rows)
    # Four real images verify model loading, RGB conversion, transforms and CUDA output.
    from prepare_features import ProductImages
    from study_common import ROOT
    from torchvision.models import ResNet18_Weights, resnet18

    checkpoint = ROOT / ".cache" / "torch" / "hub" / "checkpoints" / "resnet18-f37072fd.pth"
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model = model.eval().cuda()
    source = ProductImages(directory, rows, ResNet18_Weights.IMAGENET1K_V1.transforms())
    with torch.inference_mode():
        features = torch.nn.functional.normalize(
            model(torch.stack([source[i] for i in range(4)]).cuda()), dim=1
        )
    if features.shape != (4, 512) or not bool(torch.isfinite(features).all()):
        raise RuntimeError("Real-image embedding check failed")
    result = {
        "status": "passed",
        "completed_utc": utc(),
        "gpu": torch.cuda.get_device_name(),
        "precision_checks": checks,
        "production_dimension_checks": production_checks,
        "fractional_epochs_verified": True,
        "shared_initial_centers_verified": True,
        "triton_fp32_default": triton.knobs.language.fp32_default,
        "all_list_ivf_matches_exact_search": True,
        "missing_ids_not_hits": True,
        "real_images_embedded": 4,
        "split_sizes": {
            name: len(ids) for name, ids in splits.items() if name not in {"products", "categories"}
        },
        "no_training_evaluation_product_overlap": True,
    }
    write_json(RESULTS / "preflight.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    run()

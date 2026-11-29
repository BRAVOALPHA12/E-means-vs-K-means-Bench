"""Check the released Flash-KMeans GPU path without touching Version 1 results."""

import hashlib
import importlib.metadata
import inspect
import json
import time
from pathlib import Path

import numpy as np
import torch

STUDY = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lloyd_reference(x, centers, steps):
    x = x.float()
    centers = centers.float().clone()
    for _ in range(steps):
        labels = torch.cdist(x, centers).argmin(dim=1)
        sums = torch.zeros_like(centers)
        sums.index_add_(0, labels, x)
        counts = torch.bincount(labels, minlength=len(centers)).float()
        centers = torch.where((counts > 0)[:, None], sums / counts.clamp_min(1)[:, None], centers)
    return centers


def loss(x, centers):
    labels = torch.cdist(x.float(), centers.float()).argmin(dim=1)
    residual = x.double() - centers[labels].double()
    return float(residual.square().sum(dim=1).mean().cpu())


def main():
    from flash_kmeans import batch_kmeans_Euclid
    from faiss.contrib.e_means import QuantizedEmeans

    (STUDY / "results").mkdir(exist_ok=True)
    assert torch.cuda.is_available(), "CUDA is unavailable"
    assert importlib.metadata.version("flash-kmeans") == "0.3.1"
    assert batch_kmeans_Euclid.__module__ == "flash_kmeans.kmeans_triton_impl", batch_kmeans_Euclid.__module__
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    source = Path(inspect.getfile(batch_kmeans_Euclid))
    environment = {
        "gpu": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "flash_kmeans": importlib.metadata.version("flash-kmeans"),
        "triton_windows": importlib.metadata.version("triton-windows"),
        "flash_function_module": batch_kmeans_Euclid.__module__,
        "flash_source": str(source), "flash_source_sha256": sha(source),
        "dependency_note": "The Windows Triton distribution replaces the Linux-only package requirement; upstream source is unchanged.",
        "lock_sha256": sha(STUDY / "uv.lock"),
    }
    checks = []
    for n, d, k, dtype in [(1024, 32, 8, torch.float32),
                           (4096, 128, 64, torch.float16),
                           (4096, 512, 32, torch.float16)]:
        torch.manual_seed(20261121)
        means = torch.randn(k, d, device="cuda") * 4
        labels = torch.arange(n, device="cuda") % k
        x = (means[labels] + 0.1 * torch.randn(n, d, device="cuda")).to(dtype)
        initial = (means + 0.15 * torch.randn_like(means)).to(dtype)
        original = initial.clone()
        reference = lloyd_reference(x, initial, 3)
        expected = loss(x, reference)
        start = time.perf_counter()
        _, centers, iterations = batch_kmeans_Euclid(
            x.unsqueeze(0), n_clusters=k, max_iters=3, tol=-1,
            init_centroids=initial.unsqueeze(0).clone(), verbose=False,
        )
        torch.cuda.synchronize()
        cold_seconds = time.perf_counter() - start
        centers = centers[0].float()
        ratio = loss(x, centers) / expected
        assert int(iterations) == 3
        assert torch.equal(initial, original)
        assert torch.isfinite(centers).all()
        assert ratio < (1.0001 if dtype == torch.float32 else 1.03), ratio
        model = QuantizedEmeans(d, k, nepochs=2, seed=0, quantizer=None,
                               assignment_backend="triton", capture_assignments=False)
        e_centers, _ = model.train(x, init_centroids=initial.float().clone())
        e_ratio = loss(x, e_centers) / expected
        assert np.isfinite(e_ratio) and e_ratio < 1.03, e_ratio
        check = {"n": n, "d": d, "k": k, "dtype": str(dtype),
                 "flash_iterations": int(iterations), "flash_loss_vs_exact_lloyd": ratio,
                 "emeans_loss_vs_exact_lloyd": e_ratio, "cold_call_seconds": cold_seconds,
                 "all_outputs_finite": True, "initial_centroids_unchanged": True}
        checks.append(check)
        print(json.dumps(check), flush=True)
    kernel_names, profiler_error = [], None
    try:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            batch_kmeans_Euclid(x.unsqueeze(0), n_clusters=k, max_iters=1, tol=-1,
                                init_centroids=initial.unsqueeze(0).clone(), verbose=False)
            torch.cuda.synchronize()
        kernel_names = sorted({event.name for event in prof.events()
                               if str(event.device_type).endswith("CUDA")})
    except Exception as error:
        profiler_error = str(error)
    result = {"status": "passed", "scope": "GPU compatibility and correctness smoke check, not a benchmark",
              "environment": environment, "checks": checks,
              "observed_cuda_kernels": kernel_names, "profiler_error": profiler_error}
    (STUDY / "results" / "flash_compatibility.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Flash-KMeans 0.3.1 accelerated checks passed.", flush=True)


if __name__ == "__main__":
    main()

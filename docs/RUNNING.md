# Reproduce the experiments

Run commands from the repository root. Existing Python 3.10–3.12 is required; use an explicit
path for `--python` or bootstrap's `-Python` argument if `python` is not on PATH. The PowerShell
wrappers target the tested Windows setup. They keep package and runtime state project-local.

## Install and validate

```powershell
.\scripts\bootstrap.ps1
.\scripts\uv.ps1 run --frozen --extra vision --group dev pytest -q
.\scripts\uv.ps1 run --frozen --extra vision python -m emeans_bench doctor

# CUDA runtime plus the compatible Windows Triton wheel, inside .venv-gpu.
.\scripts\uv-gpu.ps1 sync --frozen --extra triton --python python
```

## General CPU and GPU studies

Choose new output directories. To recover an interrupted benchmark, use `--resume` with
the exact original arguments. Curation currently requires a fresh directory.

```powershell
.\scripts\uv.ps1 run --frozen --extra vision python -m emeans_bench run --suite synthetic --seeds 10 --include-oracle --output results/my-cpu-general

.\scripts\uv-gpu.ps1 run --frozen --extra triton python -m emeans_bench run --device cuda --gpu-backend triton --suite synthetic --datasets balanced_32d embedding_like_64d rare_isolated_8d --seeds 5 --include-oracle --output results/my-gpu-triton-general

.\scripts\uv-gpu.ps1 run --frozen --extra triton python -m emeans_bench run --device cuda --gpu-backend native --suite synthetic --datasets balanced_32d embedding_like_64d rare_isolated_8d --seeds 5 --include-oracle --output results/my-gpu-native-general

# Separate exploratory scale extension: 100,000 x 128d, k=512.
.\scripts\uv-gpu.ps1 run --frozen --extra triton python -m emeans_bench run --device cuda --gpu-backend triton --suite scale --seeds 5 --initializations random --output results/my-gpu-scale
```

## Image embeddings and curation

```powershell
.\scripts\uv.ps1 run --frozen --extra vision python -m emeans_bench prepare-images

.\scripts\uv.ps1 run --frozen --extra vision python -m emeans_bench run --suite all --seeds 10 --datasets cifar10_resnet18 cifar10_resnet18_longtail cifar10_resnet18_longtail_balanced_test --output results/my-cpu-images

.\scripts\uv-gpu.ps1 run --frozen --extra triton python -m emeans_bench run --device cuda --gpu-backend triton --suite all --seeds 5 --datasets cifar10_resnet18 cifar10_resnet18_longtail cifar10_resnet18_longtail_balanced_test --output results/my-gpu-images

.\scripts\uv-gpu.ps1 run --frozen --extra triton python -m emeans_bench curate --device cuda --gpu-backend triton --seeds 5 --output results/my-curation

.\scripts\uv.ps1 run --frozen --extra vision python -m emeans_bench report results/my-cpu-images
```

Image extraction uses official CIFAR-10 downloads and pretrained ResNet-18 weights. Their
checksums, transforms, sample indices and feature-file hash are recorded. Dataset/model
files are excluded from the GitHub bundle; rerun extraction to reproduce them.

## Reuse the representative selector

```python
from faiss.contrib.e_means import NumpyEmeans
from emeans_bench.curation import representative_indices

# features is a contiguous float32 matrix, one row per source image.
keep = 1000
centroids, _ = NumpyEmeans(features.shape[1], keep, seed=0).train(features)
source_indices = representative_indices(features, centroids, budget=keep, seed=0)
```

## Build the benchmark source bundle

The source bundle includes benchmark code, dependency locks, protocols, research results
and all README animations. The V2.1 README addendum template is kept in `docs/templates/`.
Social post drafts, post templates, link settings and publishing backups are local-only.

```powershell
.\scripts\uv.ps1 run --offline --no-sync python scripts/build_release.py
.\scripts\uv.ps1 run --offline --no-sync python scripts/verify_release.py
```

This creates `dist/e-means-github.zip` and a clean source export in `dist/platforms/github/`.
It excludes social drafts, virtual environments, caches, downloaded data, model weights
and runtime logs. Raw research provenance can contain original machine paths; it remains
unchanged. The optional larger prediction archives are in `dist/e-means-evidence.zip`.

## Rebuild animated explanations

```powershell
.\scripts\uv.ps1 sync --frozen --extra vision --extra media --group dev --python python
.\scripts\uv.ps1 run --frozen --extra vision --extra media python scripts/build_animations.py
.\scripts\uv.ps1 run --frozen --extra vision --extra media python scripts/build_release.py
```

The bundled encoder lives inside `.venv`; no system encoder installation is needed.
The image clip needs prepared embeddings and saved curation indices. See the
[animation gallery](ANIMATIONS.md) for provenance, format details, captions and detached
rendering. Rebuilding the source bundle includes the existing GIFs, posters, videos and
captions without requiring any post drafts. No experiment campaign is rerun.

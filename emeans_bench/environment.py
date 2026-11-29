"""Keep runtime state local and capture the environment used for each run."""

import hashlib
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def local_caches() -> None:
    for key, suffix in {
        "MPLCONFIGDIR": "matplotlib",
        "TORCH_HOME": "torch",
        "HF_HOME": "huggingface",
        "XDG_CACHE_HOME": "",
        "TRITON_CACHE_DIR": "triton",
        "TRITON_DUMP_DIR": "triton-dump",
        "TORCHINDUCTOR_CACHE_DIR": "torchinductor",
        "CUDA_CACHE_PATH": "cuda",
        "TEMP": "tmp",
        "TMP": "tmp",
    }.items():
        destination = ROOT / ".cache" / suffix
        destination.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(destination)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_sources(output: Path) -> None:
    """Store the exact lockfile and a small source archive alongside each new study."""
    lock = ROOT / ("gpu/uv.lock" if "gpu" in sys.prefix else "uv.lock")
    if not (output / "uv.lock").exists():
        shutil.copy2(lock, output / "uv.lock")
    archive = output / "source.zip"
    if not archive.exists():
        files = [
            *sorted((ROOT / "emeans_bench").glob("*.py")),
            *sorted((ROOT / "tests").glob("*.py")),
            ROOT / "pyproject.toml",
            ROOT / "gpu" / "pyproject.toml",
        ]
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as stream:
            for path in files:
                stream.write(path, path.relative_to(ROOT).as_posix())


def environment() -> dict:
    import faiss
    import psutil
    from faiss.contrib.e_means import NumpyEmeans

    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        gpu = "unavailable"
    packages = {}
    for name in [
        "faiss-cpu",
        "numpy",
        "scipy",
        "scikit-learn",
        "torch",
        "torchvision",
        "triton-windows",
    ]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    import inspect

    official_source = Path(inspect.getfile(NumpyEmeans))
    return {
        "python": sys.version,
        "executable": sys.executable,
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": psutil.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "ram_bytes": psutil.virtual_memory().total,
        "gpu_inventory_not_used_for_clustering": gpu,
        "clustering_device": "cuda" if "gpu" in sys.prefix else "cpu",
        "packages": packages,
        "faiss_compile_options": faiss.get_compile_options(),
        "official_emeans_source": str(official_source),
        "official_emeans_sha256": sha256(official_source),
        "uv_lock_sha256": sha256(ROOT / ("gpu/uv.lock" if "gpu" in sys.prefix else "uv.lock")),
        "runtime_caches": {k: os.environ.get(k) for k in ["TORCH_HOME", "MPLCONFIGDIR", "TEMP"]},
    }

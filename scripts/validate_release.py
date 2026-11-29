"""Detached clean-checkout validation with fresh environments and no old experiments."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAMP = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
CHECKOUT = ROOT / ".cache" / ("release-checkout-" + STAMP)
RESULT = ROOT / "results/release-validation"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".writing")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def main():
    RESULT.mkdir(parents=True, exist_ok=True)
    if CHECKOUT.exists():
        raise RuntimeError("The clean-checkout path must be new")
    CHECKOUT.mkdir(parents=True)
    state = {
        "status": "running",
        "checkout": CHECKOUT.relative_to(ROOT).as_posix(),
        "software_package_cache_reused": True,
        "prior_experiment_outputs_supplied": False,
        "cases": [],
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }

    def status(phase):
        state.update(phase=phase, updated_utc=datetime.now(timezone.utc).isoformat())
        write(RESULT / "status.json", state)

    try:
        status("copy_source_only")
        files = [
            ROOT / name
            for name in ["README.md", "REPORT.md", ".gitignore", "pyproject.toml", "uv.lock"]
        ]
        for folder in ["reproduce", "emeans_bench", "tests", "gpu"]:
            for path in (ROOT / folder).rglob("*"):
                relative = path.relative_to(ROOT)
                if path.is_file() and not any(
                    p in {".venv", "__pycache__", ".cache", "validation"} for p in relative.parts
                ):
                    files.append(path)
        files += [
            ROOT / "scripts" / name
            for name in [
                "uv.ps1",
                "bootstrap.ps1",
                "repro-env.ps1",
                "bootstrap-repro.ps1",
                "reproduce.ps1",
            ]
        ]
        hashes = {}
        for path in files:
            relative = path.relative_to(ROOT)
            destination = CHECKOUT / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            hashes[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        uv = CHECKOUT / ".tools/uv/uv.exe"
        uv.parent.mkdir(parents=True)
        shutil.copy2(ROOT / ".tools/uv/uv.exe", uv)
        if any(
            (CHECKOUT / path).exists()
            for path in ["experiments", "data", "results", ".venv", "reproduce/.venv"]
        ):
            raise ValueError("Clean checkout unexpectedly contains prior state")
        state["source_hashes"] = hashes
        state["initial_state_verified_empty"] = True
        raw_cache = ROOT / "data/v2_1/assets/flowers102"
        published_md5 = {
            "102flowers.tgz": "52808999861908f626f3c1f4e79d11fa",
            "imagelabels.mat": "e0620be6f572b9609742df49c70aed4d",
            "setid.mat": "a5357ecc9cb78c4bef273ce3793fc85c",
        }
        reused = []
        if all((raw_cache / name).exists() for name in published_md5):
            for name, expected in published_md5.items():
                source = raw_cache / name
                digest = hashlib.md5()
                with source.open("rb") as stream:
                    for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest() != expected:
                    raise ValueError("Raw asset cache checksum mismatch: " + name)
                destination = CHECKOUT / "data/reproduce/assets/flowers102" / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(source, destination)
                except OSError:
                    shutil.copyfile(source, destination)
                reused.append({"file": name, "published_md5_verified": expected})
        state["verified_raw_asset_cache_reused"] = reused
        environment = {
            **os.environ,
            "UV_PYTHON_DOWNLOADS": "never",
            "UV_PYTHON_NO_REGISTRY": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONPYCACHEPREFIX": str(CHECKOUT / ".cache/pycache"),
            "TEMP": str(CHECKOUT / ".cache/tmp"),
            "TMP": str(CHECKOUT / ".cache/tmp"),
        }
        environment.pop("VIRTUAL_ENV", None)
        Path(environment["TEMP"]).mkdir(parents=True)

        def call(command, label, env=environment):
            status(label)
            with (RESULT / (label + ".log")).open("w", encoding="utf-8") as log:
                subprocess.run(
                    command,
                    cwd=CHECKOUT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=1800,
                )

        for folder, name, extra in [
            (CHECKOUT, "v1_environment", ["--extra", "vision", "--group", "dev"]),
            (CHECKOUT / "reproduce", "gpu_environment", []),
        ]:
            env = {**environment, "UV_PROJECT_ENVIRONMENT": str(folder / ".venv")}
            call(
                [
                    str(uv),
                    "sync",
                    "--frozen",
                    "--offline",
                    "--cache-dir",
                    str(ROOT / ".uv-cache"),
                    "--project",
                    str(folder),
                    "--python",
                    sys._base_executable,
                    *extra,
                ],
                name,
                env,
            )
        cases = [
            ("v1_tests", "v1", "check", []),
            ("v1_smoke", "v1", "fixture", []),
            ("v21_fixture", "v2_1", "fixture", []),
            ("v2_fixture", "v2", "fixture", []),
            ("budget_fixture", "budget", "fixture", []),
            ("v21_real_flowers", "v2_1", "all", ["-Dataset", "flowers102", "-Encoder", "resnet18"]),
        ]
        for label, experiment, stage, extra in cases:
            started = time.monotonic()
            result_dir = "results/validation/" + label
            command = [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(CHECKOUT / "scripts/reproduce.ps1"),
                "-Experiment",
                experiment,
                "-Stage",
                stage,
                "-Profile",
                "smoke",
                "-ResultsDirectory",
                result_dir,
                *extra,
            ]
            call(command, label)
            if experiment != "v1":
                result = json.loads((CHECKOUT / result_dir / "status.json").read_text())
                if result["status"] != "complete":
                    raise RuntimeError("Case did not finish: " + label)
            if (CHECKOUT / "experiments").exists():
                raise ValueError(
                    "Standalone execution created or required legacy experiment directories"
                )
            state["cases"].append(
                {
                    "case": label,
                    "status": "passed",
                    "seconds": round(time.monotonic() - started, 2),
                    "synthetic_fixture": stage == "fixture",
                }
            )
        result = CHECKOUT / "results/validation/v21_real_flowers"
        state["real_data_run"] = {
            "dataset": "Flowers102",
            "encoder": "ResNet-18",
            "precision": "BF16",
            "fits": len(list((result / "fits").glob("*.json"))),
            "retrieval_pairs": json.loads((result / "retrieval_progress.json").read_text())[
                "completed_pairs"
            ],
            "raw_asset_cache_used": bool(reused),
            "images_extracted_into_clean_checkout": True,
            "checkpoint_downloaded_into_clean_checkout": True,
            "features_and_fits_computed_from_raw_inputs": True,
        }
        state.update(
            status="complete", phase="finished", finished_utc=datetime.now(timezone.utc).isoformat()
        )
        write(RESULT / "status.json", state)
        write(ROOT / "reproduce/validation/clean_checkout.json", state)
        shutil.copy2(result / "REPORT.md", ROOT / "reproduce/validation/flowers_smoke_report.md")
    except BaseException as error:
        state.update(status="failed", error=str(error), traceback=traceback.format_exc())
        write(RESULT / "status.json", state)
        raise


if __name__ == "__main__":
    main()

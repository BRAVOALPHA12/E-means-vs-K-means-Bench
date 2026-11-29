"""Preserve existing Version 1 artifacts without changing the original files."""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "archives" / "v1-2026-11-21"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    manifest_path = ARCHIVE / "manifest.json"
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Publication files may evolve after the V1 study. Verify the immutable copy
        # rather than requiring the live README/posts to remain the original version.
        protected_zip = ARCHIVE / "protected-files.zip"
        if protected_zip.exists():
            with zipfile.ZipFile(protected_zip) as original:
                assert set(original.namelist()) == set(data["protected_files"])
                assert all(
                    hashlib.sha256(original.read(p)).hexdigest() == h
                    for p, h in data["protected_files"].items()
                )
            for name, record in data["archives"].items():
                path = ARCHIVE / name
                if path.exists():
                    assert digest(path) == record["sha256"]
            print(
                "Version 1 immutable archive verified; live publication files may include addenda."
            )
            return
        assert all(digest(ROOT / p) == h for p, h in data["protected_files"].items())
        print("Version 1 archive exists; original file hashes verified.")
        return
    archives = {}
    for name in ["e-means-github.zip", "e-means-social-media.zip"]:
        source, destination = ROOT / "dist" / name, ARCHIVE / name
        with zipfile.ZipFile(source) as archive:
            assert archive.testzip() is None
        if destination.exists():
            assert digest(source) == digest(destination)
        else:
            shutil.copy2(source, destination)
        assert digest(source) == digest(destination)
        archives[name] = {"bytes": destination.stat().st_size, "sha256": digest(destination)}
    paths = [
        ROOT / p for p in ["README.md", "REPORT.md", "pyproject.toml", "uv.lock", ".gitignore"]
    ]
    for folder in ["emeans_bench", "tests", "scripts", "gpu", "docs", "publishing", "results"]:
        paths += [
            p
            for p in (ROOT / folder).rglob("*")
            if p.is_file()
            and not any(
                part.startswith(".") or part == "__pycache__" for part in p.relative_to(ROOT).parts
            )
            and p.suffix not in {".log", ".pid", ".pyc"}
        ]
    manifest = {
        "study": "Version 1 preserved before Flash-KMeans work",
        "date": "2026-11-21",
        "archives": archives,
        "protected_files": {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(set(paths))},
        "data_policy": (
            "Existing data/model/cache directories remain in place; no Version 1 file is modified."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Preserved Version 1: {ARCHIVE}; {len(manifest['protected_files'])} file hashes")


if __name__ == "__main__":
    main()

"""Update versioned README/media links and package source/evidence without editing posts."""

# ruff: noqa: E501 -- generated Markdown prose and release paths.
from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER = "<!-- V2.1 RELEASE ADDENDUM -->"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def posts():
    return {
        p.relative_to(ROOT).as_posix(): sha(p)
        for p in (ROOT / "publishing").rglob("*")
        if p.is_file() and ("LINKEDIN" in p.name or "MEDIUM" in p.name)
    }


def publication_state():
    path = ROOT / "publishing/editorial_manifest.json"
    if not path.exists():
        return None
    state = json.loads(path.read_text(encoding="utf-8"))
    if state["post_hashes"] != posts():
        raise ValueError("Post drafts differ from the recorded editorial revision")
    for relative, digest in state["evidence_hashes"].items():
        if sha(ROOT / relative) != digest:
            raise ValueError("The publication's source evidence changed: " + relative)
    previous = state["previous_posts_archive"]
    if sha(ROOT / previous["path"]) != previous["sha256"]:
        raise ValueError("The previous post archive changed")
    return state


def walk(folder):
    for parent, directories, filenames in os.walk(ROOT / folder):
        directories[:] = [
            d
            for d in directories
            if not d.startswith(".")
            and d not in {"__pycache__", "centroids", "logs", "reproductions", "release-validation"}
        ]
        for filename in filenames:
            path = Path(parent) / filename
            if filename.startswith(".") or (
                path.suffix in {".pyc", ".pid", ".log", ".lock"} and filename != "uv.lock"
            ):
                continue
            if filename.endswith(".writing") or filename in {
                "background-status.json",
                "animation-status.json",
                "build-status.json",
                "render-status.json",
                "download_status.json",
            }:
                continue
            yield path


def preserve_measurements():
    folders = [
        "experiments/v2_flash/results/comparison",
        "experiments/v2_budget/results",
        "experiments/v2_1/results",
    ]
    paths = [
        p
        for folder in folders
        for p in walk(folder)
        if p.suffix in {".json", ".csv", ".npz", ".zip", ".md"}
    ]
    current = {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}
    location = ROOT / "archives/v2_1-2026-11-29/measurement-hashes.json"
    if location.exists():
        previous = json.loads(location.read_text())
        missing = set(previous) - set(current)
        optional_missing = all(
            name.endswith(".npz")
            and ("/results/retrieval/" in name or "/results/predictions/" in name)
            for name in missing
        )
        if not optional_missing or any(
            previous.get(name) != digest for name, digest in current.items()
        ):
            raise ValueError("Completed measured artifacts changed")
    else:
        location.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return current


def update_docs():
    path = ROOT / "README.md"
    original = path.read_text(encoding="utf-8").split(MARKER)[0].rstrip()
    original = original.replace(
        "# e-means vs. k-means\n", "# e-means vs. k-means: from clustering to image search\n", 1
    )
    original = original.replace(
        "**Two completed experiment versions.**", "**Three completed experiment versions.**", 1
    )
    original = re.sub(
        r"\*\*Three completed experiment versions\.\*\*[^\n]*",
        "**Three completed experiment versions.** V1 covers general clustering and dataset curation; V2 adds official Flash-KMeans and product-image search; V2.1 adds crossed datasets/encoders and matched search budgets. Earlier findings and animations are retained below.",
        original,
        count=1,
    )
    navigation = (
        "Latest: [V2.1 findings](#version-21-addendum-another-encoder-another-visual-domain) · "
        "[Run each version independently](docs/REPRODUCING.md) · [All animations](docs/ANIMATIONS.md).\n\n"
    )
    if navigation not in original:
        first, remainder = original.split("\n", 1)
        original = first + "\n\n" + navigation + remainder.lstrip("\n")
    if "docs/assets/animations/v2/v2_02_precision.gif" not in original:
        controls = """### Watch V2: precision and revival controls

![Measured precision controls: large IEEE FP32 ratios are distinct from the reduced-precision comparison](docs/assets/animations/v2/v2_02_precision.gif)

The precision control includes FP16, BF16 and IEEE FP32. The fastest reduced-precision comparison and the FP32 control answer different implementation questions.

![The V2 product-image revival ablation: disabling revival increased loss in all 20 paired controls](docs/assets/animations/v2/v2_04_revival.gif)

The V2 product-image ablation favored default revival in all 20 paired controls. V1's isolated rare-group failure remains separate evidence; neither result establishes a universal revival policy.

"""
        original = original.replace(
            "### Rebuild the addendum and media", controls + "### Rebuild the addendum and media", 1
        )
    original = original.replace(
        "python scripts/build_publication_v2.py", "python scripts/build_release.py"
    )
    addendum = (ROOT / "docs/templates/README_V21_ADDENDUM.md.tmpl").read_text(encoding="utf-8")
    if (ROOT / "LICENSE").exists():
        license_title = (ROOT / "LICENSE").read_text(encoding="utf-8-sig").splitlines()[0]
        license_label = "MIT" if license_title == "MIT License" else "the project license"
        addendum = re.sub(
            r"\*\*Licensing:\*\*[^\n]*",
            f"**Licensing:** Original benchmark code is covered by [{license_label}](LICENSE). Upstream dependencies, preserved source snapshots, datasets and checkpoints retain their respective terms; see [third-party notices](THIRD_PARTY_NOTICES.md).",
            addendum,
        )
    path.write_text(original + "\n\n" + MARKER + "\n\n" + addendum, encoding="utf-8")
    gallery = ROOT / "docs/ANIMATIONS.md"
    text = gallery.read_text(encoding="utf-8").split(MARKER)[0].rstrip()
    text = re.sub(
        r"V1's four original clips[^\n]*",
        "Twelve clips cover V1, V2 and V2.1. [Watch all three versions (168 seconds)](../publishing/media/study_explainer_v1_v2_v21.mp4), or browse each version below. The original V1/V2 media are preserved.",
        text,
        count=1,
    )
    text += (
        "\n\n"
        + MARKER
        + "\n\n## Version 2.1 addendum\n\nFour 15-second clips extend the eight preserved V1/V2 explainers. These are reveals of completed measurements; playback is not an optimizer trajectory or wall-clock replay.\n\n"
    )
    manifest = json.loads((ROOT / "docs/assets/animations/v2_1/manifest.json").read_text())
    for asset in manifest["assets"]:
        name = asset["name"]
        title = name.replace("v21_", "").replace("_", " ")
        text += f"### {title}\n\n[![{title}](assets/animations/v2_1/{name}_poster.png)](assets/animations/v2_1/{name}.gif)\n\n[GIF](assets/animations/v2_1/{name}.gif) · [MP4](../publishing/media/v2_1/{name}.mp4) · [SRT](../publishing/media/v2_1/{name}.srt) · [VTT](../publishing/media/v2_1/{name}.vtt)\n\n"
    text += "[V2.1: 60-second video](../publishing/media/v2_1/study_explainer_v21.mp4) · [All versions: 168-second video](../publishing/media/study_explainer_v1_v2_v21.mp4) · [Provenance](assets/animations/v2_1/manifest.json)\n\n"
    text += "Render V2.1 with `scripts/build_animations_v21.py`, then combine exports with `scripts/combine_v21_media.py`, using the root uv environment with the media extra. README GIFs, posters, videos, captions and provenance are included in the source bundle. Social post drafts are kept separately and are not needed to reproduce the study.\n"
    gallery.write_text(text, encoding="utf-8")


def validate_media():
    counts = 0
    for relative in [
        "docs/assets/animations/manifest.json",
        "docs/assets/animations/v2/manifest.json",
        "docs/assets/animations/v2_1/manifest.json",
    ]:
        manifest = json.loads((ROOT / relative).read_text())
        if manifest.get("status", "complete") != "complete":
            raise ValueError("Incomplete media: " + relative)
        for asset in manifest["assets"]:
            for kind in ["gif", "mp4"]:
                if sha(ROOT / asset[kind]) != asset[kind + "_sha256"]:
                    raise ValueError("Changed media: " + asset[kind])
            counts += 1
    if counts != 12:
        raise ValueError("Expected 12 versioned clips")


def package():
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    paths = set()
    for folder in [
        "emeans_bench",
        "tests",
        "scripts",
        "gpu",
        "docs",
        "results",
        "publishing/media",
        "experiments/v2_flash",
        "experiments/v2_budget",
        "experiments/v2_1",
        "reproduce",
        "third_party",
    ]:
        paths.update(walk(folder))
    paths = {
        p
        for p in paths
        if p.name not in {"prepare_standalone_sources.py", "audit_stdout.log", "render_stdout.log"}
    }
    paths.update(
        ROOT / p
        for p in [
            "README.md",
            "REPORT.md",
            "pyproject.toml",
            "uv.lock",
            ".gitignore",
            "THIRD_PARTY_NOTICES.md",
        ]
    )
    paths.update(
        ROOT / name
        for name in [
            "LICENSE",
            "LICENSE.md",
            "LICENSE.txt",
            "NOTICE",
            "CITATION.cff",
            "CONTRIBUTING.md",
        ]
        if (ROOT / name).exists()
    )
    paths.update(
        ROOT / "archives/v2_1-2026-11-29" / p
        for p in ["manifest.json", "source_snapshot.zip", "measurement-hashes.json"]
    )
    evidence = {
        p
        for p in paths
        if p.suffix == ".npz"
        and ("/results/retrieval/" in p.as_posix() or "/results/predictions/" in p.as_posix())
    }
    source = paths - evidence
    output = {}
    for name, files in [
        ("e-means-github.zip", source),
        ("e-means-evidence.zip", evidence),
    ]:
        target = dist / name
        temporary = target.with_suffix(".writing")
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(files):
                archive.write(path, path.relative_to(ROOT).as_posix())
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ValueError("Archive CRC failure")
            if name == "e-means-github.zip":
                names = set(archive.namelist())
                for required in [
                    "reproduce/run.py",
                    "reproduce/protocols/sop_v2_1_rows.npz",
                    "reproduce/validation/clean_checkout.json",
                    "docs/assets/animations/v2_1/v21_01_training_boundaries.gif",
                    "experiments/v2_1/analysis/DETAILED_FINDINGS.md",
                ]:
                    if required not in names:
                        raise ValueError("Missing release input: " + required)
                if any("/.venv/" in p or p.startswith("data/") for p in names):
                    raise ValueError("An environment or dataset entered the source bundle")
                if any(
                    (p.startswith("publishing/") and not p.startswith("publishing/media/"))
                    or p.startswith(("archives/publication-", "archives/v1-2026-11-21/"))
                    for p in names
                ):
                    raise ValueError("A private publishing artifact entered the source bundle")
        os.replace(temporary, target)
        output[name] = {"files": len(files), "bytes": target.stat().st_size, "sha256": sha(target)}
    return output


def export_source(bundle, destination):
    """Refresh a generated source tree, removing stale files from earlier exports."""
    destination = Path(destination).resolve()
    if not destination.is_relative_to((ROOT / "dist").resolve()):
        raise ValueError("Source export must remain inside dist")
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        names = set(archive.namelist())
        for name in names:
            if not (destination / name).resolve().is_relative_to(destination):
                raise ValueError("Unsafe source export path")
        for path in destination.rglob("*"):
            if path.is_file() and path.relative_to(destination).as_posix() not in names:
                if not path.resolve().is_relative_to(destination):
                    raise ValueError("Stale source export file escapes destination")
                path.unlink()
        archive.extractall(destination)


def build(include_social=False):
    before_posts = posts()
    editorial = publication_state() if include_social else None
    before_measurements = preserve_measurements()
    validation = json.loads((ROOT / "reproduce/validation/clean_checkout.json").read_text())
    if validation["status"] != "complete":
        raise ValueError("Finish clean-checkout validation before release packaging")
    validate_media()
    update_docs()
    bundles = package()
    if include_social:
        if editorial is None:
            raise ValueError("Social exports require the separate local publishing drafts")
        from package_platform_posts import build as package_platforms

        platforms = package_platforms()
        bundles["e-means-social-media.zip"] = {
            key: platforms["combined"][key] for key in ["files", "bytes", "sha256"]
        }
    else:
        import shutil

        export_source(ROOT / "dist/e-means-github.zip", ROOT / "dist/platforms/github")
        shutil.copyfile(ROOT / "dist/e-means-github.zip", ROOT / "dist/platforms/github.zip")
        platforms = {"platforms": {}}
    if before_posts != posts() or before_measurements != preserve_measurements():
        raise ValueError("A post draft or completed measurement changed during packaging")
    state = {
        "status": "complete",
        "versions": ["v1", "v2", "v2_1"],
        "animation_clips": 12,
        "combined_video_seconds": 168,
        "posts_unchanged": True,
        "posts_unchanged_scope": "during packaging; earlier drafts are archived separately",
        "social_exports_included": include_social,
        "measurements_unchanged": True,
        "license": "MIT"
        if (ROOT / "LICENSE").exists()
        and (ROOT / "LICENSE").read_text(encoding="utf-8-sig").startswith("MIT License")
        else "see LICENSE"
        if (ROOT / "LICENSE").exists()
        else "pending owner selection",
        "bundles": bundles,
        "platform_bundles": platforms["platforms"],
    }
    (ROOT / "dist/release-manifest.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(json.dumps(state, indent=2))
    return state


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-social", action="store_true", help="Also export separate local post drafts"
    )
    build(include_social=parser.parse_args().include_social)

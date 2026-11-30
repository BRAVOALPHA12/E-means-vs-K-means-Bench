"""Check that the source bundle ships validated runtime code and complete README media."""

import hashlib
import json
import re
import zipfile

from build_release import ROOT, posts, preserve_measurements, publication_state, validate_media
from package_platform_posts import EXPORTS, local_article, media_files, substitute_links


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    validation = json.loads((ROOT / "reproduce/validation/clean_checkout.json").read_text())
    if validation["status"] != "complete" or len(validation["cases"]) != 6:
        raise ValueError("Clean-copy validation did not pass every case")
    validated = {
        name: value
        for name, value in validation["source_hashes"].items()
        if name.startswith(("reproduce/", "scripts/", "emeans_bench/", "tests/", "gpu/"))
        or name in {"pyproject.toml", "uv.lock"}
    }
    for relative, update in validation.get("validated_source_updates", {}).items():
        if any(check["status"] != "passed" for check in update["checks"]):
            raise ValueError("A targeted follow-up check failed")
        validated[relative] = update["sha256"]
    with zipfile.ZipFile(ROOT / "dist/e-means-github.zip") as archive:
        for relative, expected in validated.items():
            if (
                digest((ROOT / relative).read_bytes()) != expected
                or digest(archive.read(relative)) != expected
            ):
                raise ValueError("Packaged runtime differs from validated code: " + relative)
        if any(
            (name.startswith("publishing/") and not name.startswith("publishing/media/"))
            or name.startswith(("archives/publication-", "archives/v1-2026-11-21/"))
            for name in archive.namelist()
        ):
            raise ValueError("The source ZIP contains a private publishing artifact")
        if not any(name.startswith("experiments/v2_1/") for name in archive.namelist()):
            raise ValueError("Missing V2.1 release content")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    gifs = re.findall(r"!\[[^\]]*\]\(([^)]+\.gif)\)", readme)
    if len(gifs) != 12 or any(not (ROOT / path).exists() for path in gifs):
        raise ValueError("README must embed all 12 versioned GIFs")
    broken = []
    for target in re.findall(r"\]\(([^)]+)\)", readme):
        if target.startswith(("http:", "https:", "#", "mailto:")):
            continue
        path = target.split("#", 1)[0]
        if path and not (ROOT / path).exists():
            broken.append(path)
    if broken:
        raise ValueError("Broken README links: " + repr(broken))
    validate_media()
    measured = preserve_measurements()
    release = json.loads((ROOT / "dist/release-manifest.json").read_text())
    social = release.get("social_exports_included", False)
    editorial, media = None, {}
    if social:
        # An explicit editorial revision supersedes the earlier hold on post changes.
        # Packaging still verifies the new post hashes and all original measurements.
        editorial = publication_state()
        if editorial is None:
            preserved = json.loads((ROOT / "archives/v2_1-2026-11-29/manifest.json").read_text())[
                "protected_hashes"
            ]
            for name, value in posts().items():
                if name in preserved and value != preserved[name]:
                    raise ValueError("A Medium or LinkedIn draft changed")
        else:
            for name in ["MEDIUM_POST.md", "LINKEDIN_POST.txt"]:
                content = (ROOT / "publishing" / name).read_text(encoding="utf-8")
                if any(version not in content for version in ["V1", "V2", "V2.1"]):
                    raise ValueError("A post is missing a study version: " + name)
            linkedin = (ROOT / "publishing/LINKEDIN_POST.txt").read_text(encoding="utf-8")
            if len(linkedin) > 3000:
                raise ValueError("LinkedIn post exceeds the publication character budget")
            medium = (ROOT / "publishing/MEDIUM_POST.md").read_text(encoding="utf-8")
            v21_images = re.findall(r"!\[[^\]]*\]\(([^)]+animations/v2_1/[^)]+\.gif)\)", medium)
            if len(v21_images) != 4:
                raise ValueError("The Medium addendum needs all four V2.1 animations")
        media = media_files()
        for platform in ["medium", "linkedin"]:
            for original, relative in media.items():
                if digest((EXPORTS / platform / relative).read_bytes()) != digest(
                    original.read_bytes()
                ):
                    raise ValueError(
                        "Changed platform media copy: " + platform + "/" + str(relative)
                    )
            if len(list((EXPORTS / platform / "media").rglob("*.gif"))) != 12:
                raise ValueError("A platform folder is missing versioned GIFs")
        links = json.loads((ROOT / "publishing/links.json").read_text(encoding="utf-8-sig"))
        for platform, name in [("medium", "MEDIUM_POST.md"), ("linkedin", "LINKEDIN_POST.txt")]:
            expected = (ROOT / "publishing" / name).read_text(encoding="utf-8")
            if platform == "medium":
                expected = local_article(expected, media)
            if (EXPORTS / platform / name).read_text(encoding="utf-8") != substitute_links(
                expected, links
            ):
                raise ValueError("The exported draft differs from the current post: " + platform)
    with zipfile.ZipFile(ROOT / "dist/e-means-github.zip") as archive:
        for relative in archive.namelist():
            if digest((EXPORTS / "github" / relative).read_bytes()) != digest(
                archive.read(relative)
            ):
                raise ValueError("GitHub folder differs from source archive: " + relative)
    if social:
        with zipfile.ZipFile(ROOT / "dist/e-means-social-media.zip") as archive:
            folders = {name.split("/", 1)[0] for name in archive.namelist() if "/" in name}
            if folders != {"github", "medium", "linkedin"}:
                raise ValueError("The combined posting bundle needs all three platform folders")
    result = {
        "status": "passed",
        "validated_runtime_files_checked": len(validated),
        "readme_gifs": len(gifs),
        "broken_readme_links": broken,
        "versioned_clips": 12,
        "completed_measurement_files_checked": len(measured),
        "project_license_present": (ROOT / "LICENSE").exists(),
        "project_license": (ROOT / "LICENSE").read_text(encoding="utf-8-sig").splitlines()[0]
        if (ROOT / "LICENSE").exists()
        else None,
        "post_drafts_match_recorded_revision": True if social else None,
        "private_publishing_artifacts_excluded": True,
        "platform_folders": ["github", "medium", "linkedin"] if social else ["github"],
        "media_files_verified_per_social_folder": len(media),
    }
    (ROOT / "dist/verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

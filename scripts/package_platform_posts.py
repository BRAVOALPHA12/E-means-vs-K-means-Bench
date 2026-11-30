"""Create self-contained GitHub, Medium and LinkedIn posting folders."""

# ruff: noqa: E501 -- generated posting instructions and media links.
from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

from build_release import export_source

ROOT = Path(__file__).resolve().parents[1]
EXPORTS = ROOT / "dist/platforms"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def media_files():
    files = {}
    for version, source in [
        ("v1", "docs/assets/animations/manifest.json"),
        ("v2", "docs/assets/animations/v2/manifest.json"),
        ("v2_1", "docs/assets/animations/v2_1/manifest.json"),
    ]:
        manifest = json.loads((ROOT / source).read_text())
        for asset in manifest["assets"]:
            for kind in ["gif", "mp4", "poster"]:
                path = ROOT / asset[kind]
                files[path.resolve()] = Path("media") / version / path.name
            for suffix in [".srt", ".vtt"]:
                path = (ROOT / asset["mp4"]).with_suffix(suffix)
                if path.exists():
                    files[path.resolve()] = Path("media") / version / path.name
    for path in (ROOT / "publishing/media").rglob("*.mp4"):
        if path.name in {
            "study_explainer.mp4",
            "v2_explainer.mp4",
            "study_explainer_v21.mp4",
            "study_explainer_v1_v2.mp4",
            "study_explainer_v1_v2_v21.mp4",
        }:
            for item in [path, path.with_suffix(".srt"), path.with_suffix(".vtt")]:
                if item.exists():
                    files[item.resolve()] = Path("media/combined") / item.name
    for folder, version in [
        ("experiments/v2_flash/analysis", "v2"),
        ("experiments/v2_1/analysis", "v2_1"),
    ]:
        for path in (ROOT / folder).iterdir():
            if path.suffix in {".png", ".svg"}:
                files[path.resolve()] = Path("media/figures") / version / path.name
    for name in ["benchmark_overview.png", "curation_accuracy.png"]:
        path = ROOT / "docs/assets" / name
        if path.exists():
            files[path.resolve()] = Path("media/figures/v1") / name
    return files


def copy_media(folder, files):
    for source, relative in files.items():
        target = folder / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    lines = [
        "# Choose your media",
        "",
        "All three study versions are included. Each platform folder has its own copies.",
        "",
        "| Clip | GIF | Video | Poster |",
        "|---|---|---|---|",
    ]
    for source, relative in files.items():
        if source.suffix == ".gif":
            stem = relative.stem
            parent = relative.parent
            lines.append(
                f"| {stem} | [GIF]({relative.as_posix()}) | [MP4]({(parent / (stem + '.mp4')).as_posix()}) | [Poster]({(parent / (stem + '_poster.png')).as_posix()}) |"
            )
    lines += [
        "",
        "Combined videos and matching captions are in `media/combined/`; individual captions sit beside each clip. Scientific figures are in `media/figures/`.",
        "",
    ]
    (folder / "MEDIA_INDEX.md").write_text("\n".join(lines), encoding="utf-8")


def substitute_links(text, links):
    for token, key in [("GITHUB_REPO_URL", "github_url"), ("MEDIUM_ARTICLE_URL", "medium_url")]:
        if links.get(key):
            text = text.replace(token, links[key])
    return text


def local_article(text, files):
    def replace(match):
        destination = match.group(1)
        if destination.startswith(("https:", "http:", "#")) or destination in {
            "GITHUB_REPO_URL",
            "MEDIUM_ARTICLE_URL",
        }:
            return match.group(0)
        path = (ROOT / "publishing" / destination.split("#", 1)[0]).resolve()
        if path in files:
            return "](" + files[path].as_posix() + ")"
        if path.is_relative_to(ROOT) and path.exists():
            suffix = "#" + destination.split("#", 1)[1] if "#" in destination else ""
            return "](GITHUB_REPO_URL/blob/main/" + path.relative_to(ROOT).as_posix() + suffix + ")"
        return match.group(0)

    return re.sub(r"\]\(([^)]+)\)", replace, text)


def write_zip(path, files, base):
    temporary = path.with_suffix(".writing")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for item in sorted(files):
            archive.write(item, item.relative_to(base).as_posix())
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError("Posting archive failed its CRC check")
    temporary.replace(path)
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "files": len(files),
        "bytes": path.stat().st_size,
        "sha256": sha(path),
    }


def build():
    EXPORTS.mkdir(parents=True, exist_ok=True)
    github, medium, linkedin = [EXPORTS / name for name in ["github", "medium", "linkedin"]]
    for folder in [github, medium, linkedin]:
        if not folder.resolve().is_relative_to((ROOT / "dist").resolve()):
            raise ValueError("Posting output escapes dist")
        folder.mkdir(exist_ok=True)
    source_zip = ROOT / "dist/e-means-github.zip"
    export_source(source_zip, github)
    files = media_files()
    for folder in [medium, linkedin]:
        copy_media(folder, files)
    links = json.loads((ROOT / "publishing/links.json").read_text(encoding="utf-8-sig"))
    article = local_article((ROOT / "publishing/MEDIUM_POST.md").read_text(encoding="utf-8"), files)
    (medium / "MEDIUM_POST.md").write_text(substitute_links(article, links), encoding="utf-8")
    (linkedin / "LINKEDIN_POST.txt").write_text(
        substitute_links(
            (ROOT / "publishing/LINKEDIN_POST.txt").read_text(encoding="utf-8"), links
        ),
        encoding="utf-8",
    )
    (medium / "START_HERE.md").write_text(
        "# Medium\n\n`MEDIUM_POST.md` includes V1, V2 and the V2.1 addendum. Use `MEDIA_INDEX.md` to choose GIFs, videos or figures.\n\nMedium cannot directly upload a local Markdown file as a story. Open the Markdown preview, copy its rendered text into a new Medium draft, then check headings, tables, code and links. Upload each GIF/PNG from this folder's `media/` directories at its place in the article; local image paths do not transfer. Replace URL placeholders before publishing. See [Medium's instructions](https://help.medium.com/hc/en-us/articles/1500009146761-Can-I-upload-a-Microsoft-Word-document-PDF-file-or-other-file-to-publish-as-a-Medium-story).\n\nThe four V2.1 GIFs are in `media/v2_1/`. All three versions' media are included.\n",
        encoding="utf-8",
    )
    (linkedin / "START_HERE.md").write_text(
        "# LinkedIn\n\n`LINKEDIN_POST.txt` summarizes V1, V2 and V2.1 in plain English and points readers to Medium and GitHub for the detailed comparison. Attach `media/combined/study_explainer_v1_v2_v21.mp4` for all versions, or choose an individual clip in `MEDIA_INDEX.md`. Matching SRT captions are included. Replace the GitHub and Medium URL placeholders before publishing.\n",
        encoding="utf-8",
    )
    (EXPORTS / "README.md").write_text(
        "# Platform posting bundles\n\n- `github/`: complete repository, with README, code, docs and its media at the original working paths.\n- `medium/`: current article draft plus its own media copies.\n- `linkedin/`: current post draft plus its own media copies.\n\nEach platform also has its own ZIP. The article/post wording is preserved; only the Medium copy's asset links are adapted for this folder. The main `e-means-social-media.zip` contains all three folders.\n",
        encoding="utf-8",
    )
    for folder in [medium, linkedin]:
        for source, relative in files.items():
            if sha(folder / relative) != sha(source):
                raise ValueError("A platform media copy differs from its source")
    for image in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", (medium / "MEDIUM_POST.md").read_text()):
        if not image.startswith(("http:", "https:")) and not (medium / image).exists():
            raise ValueError("Missing Medium image: " + image)
    bundles = {}
    shutil.copyfile(source_zip, EXPORTS / "github.zip")
    bundles["github"] = {
        "path": "dist/platforms/github.zip",
        "bytes": source_zip.stat().st_size,
        "sha256": sha(source_zip),
    }
    for name, folder in [("medium", medium), ("linkedin", linkedin)]:
        bundles[name] = write_zip(
            EXPORTS / (name + ".zip"), [p for p in folder.rglob("*") if p.is_file()], folder
        )
    all_files = [
        p for folder in [github, medium, linkedin] for p in folder.rglob("*") if p.is_file()
    ]
    all_files.append(EXPORTS / "README.md")
    combined = write_zip(ROOT / "dist/e-means-social-media.zip", all_files, EXPORTS)
    result = {
        "status": "complete",
        "platforms": bundles,
        "combined": combined,
        "media_files_per_social_platform": len(files),
        "source_posts_edited": False,
    }
    (EXPORTS / "manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))

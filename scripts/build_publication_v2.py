"""Append V2 to the original V1 publications and package both versions for sharing."""
# ruff: noqa: E501
# Long literals are publication copy and generated Markdown table rows.

from __future__ import annotations

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

from build_publication import make_context, render

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "publishing/templates/v2"
ANALYSIS = ROOT / "experiments/v2_flash/analysis/analysis.json"
ARCHIVE = ROOT / "archives/v1-2026-11-21"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preserve_v1():
    manifest = read(ARCHIVE / "manifest.json")
    protected = ARCHIVE / "protected-files.zip"
    if not protected.exists():
        for name, digest in manifest["protected_files"].items():
            if sha(ROOT / name) != digest:
                raise RuntimeError(
                    "V1 live files changed before the immutable copy was made: " + name
                )
        with zipfile.ZipFile(protected, "w", zipfile.ZIP_DEFLATED) as output:
            for name in manifest["protected_files"]:
                output.write(ROOT / name, name)
    with zipfile.ZipFile(protected) as original:
        if set(original.namelist()) != set(manifest["protected_files"]):
            raise RuntimeError("Incomplete V1 preservation archive")
        for name, digest in manifest["protected_files"].items():
            if hashlib.sha256(original.read(name)).hexdigest() != digest:
                raise RuntimeError("Archived V1 content hash mismatch: " + name)
    for name, metadata in manifest["archives"].items():
        if (ARCHIVE / name).exists() and sha(ARCHIVE / name) != metadata["sha256"]:
            raise RuntimeError("Original V1 publication archive changed")


def context():
    v1, _, _ = make_context()
    data = read(ANALYSIS)
    if read(ROOT / "experiments/v2_flash/results/comparison/status.json")["status"] != "complete":
        raise RuntimeError("Wait for V2 to finish before refreshing publications")
    if data["audit"]["status"] != "passed":
        raise RuntimeError("V2 must pass the independent audit")
    output = dict(v1)
    output.update(
        V2_FITS=f"{data['audit']['fit_files']:,}",
        V2_INDEXES=str(data["audit"]["retrieval_indexes"]),
    )
    for dtype in ["fp16", "bf16", "fp32"]:
        values = [r["speedup"]["value"] for r in data["crossing_groups"] if r["precision"] == dtype]
        output[dtype.upper() + "_RANGE"] = f"{min(values):.2f}–{max(values):.2f}x"
    values = [r["speedup"]["value"] for r in data["paper_precision_pairing"]]
    output["PAPER_RANGE"] = f"{min(values):.2f}–{max(values):.2f}x"
    example = next(
        r
        for r in data["search_groups"]
        if r["precision"] == "fp16"
        and r["workload"] == "natural"
        and r["k"] == 1024
        and r["nprobe"] == 1
    )
    output["FLASH_R10"] = f"{example['flash_product_recall_at_10'] * 100:.2f}"
    output["EMEANS_R10"] = f"{example['emeans_product_recall_at_10'] * 100:.2f}"
    lines = [
        "| Precision | Training distribution | Clusters | Median e-means epochs | Median warm-fit speedup |",
        "|---|---|---:|---:|---:|",
    ]
    for row in data["crossing_groups"]:
        lines.append(
            f"| {row['precision'].upper()} | {'Natural' if row['workload'] == 'natural' else 'Long-tail'} | {row['k']:,} | {row['epochs']['value']:.1f} | {row['speedup']['value']:.2f}x |"
        )
    output["V2_TIMING_TABLE"] = "\n".join(lines)
    return output


def original_text(filename):
    with zipfile.ZipFile(ARCHIVE / "protected-files.zip") as original:
        return original.read(filename).decode("utf-8")


def add_notice(text, notice):
    title, rest = text.split("\n", 1)
    return title + "\n\n" + notice + "\n" + rest


def combine_video():
    import imageio_ffmpeg

    root = ROOT / "publishing/media"
    v1, v2 = root / "study_explainer.mp4", root / "v2/v2_explainer.mp4"
    combined = root / "study_explainer_v1_v2.mp4"
    encoder = imageio_ffmpeg.get_ffmpeg_exe()
    combined_manifest = root / "v1_v2_manifest.json"
    signature = {"v1_sha256": sha(v1), "v2_sha256": sha(v2)}
    if (
        combined.exists()
        and combined_manifest.exists()
        and all(read(combined_manifest).get(k) == v for k, v in signature.items())
    ):
        return
    listing = ROOT / ".cache/animation-render-v2/v1_v2_concat.txt"
    listing.parent.mkdir(parents=True, exist_ok=True)
    listing.write_text(f"file '{v1.as_posix()}'\nfile '{v2.as_posix()}'", encoding="utf-8")
    subprocess.run(
        [
            encoder,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(combined),
        ],
        check=True,
    )

    # Caption clocks follow the preserved 52s V1 clip and then the new 56s V2 clip.
    def to_ms(value):
        h, m, rest = value.replace(",", ".").split(":")
        return round((int(h) * 3600 + int(m) * 60 + float(rest)) * 1000)

    def clock(value, vtt=False):
        h, value = divmod(value, 3600000)
        m, value = divmod(value, 60000)
        s, ms = divmod(value, 1000)
        return f"{h:02}:{m:02}:{s:02}{'.' if vtt else ','}{ms:03}"

    cues = []
    for path, offset in [(v1.with_suffix(".srt"), 0), (v2.with_suffix(".srt"), 52000)]:
        for block in path.read_text(encoding="utf-8").strip().split("\n\n"):
            lines = block.splitlines()
            start, end = lines[1].split(" --> ")
            cues.append((to_ms(start) + offset, to_ms(end) + offset, "\n".join(lines[2:])))
    srt, vtt = [], ["WEBVTT", ""]
    for i, (start, end, text) in enumerate(cues, 1):
        srt += [str(i), f"{clock(start)} --> {clock(end)}", text, ""]
        vtt += [f"{clock(start, True)} --> {clock(end, True)}", text, ""]
    combined.with_suffix(".srt").write_text("\n".join(srt), encoding="utf-8")
    combined.with_suffix(".vtt").write_text("\n".join(vtt), encoding="utf-8")
    subprocess.run([encoder, "-v", "error", "-i", str(combined), "-f", "null", "-"], check=True)
    combined_manifest.write_text(
        json.dumps(
            {
                **signature,
                "combined_seconds": 108,
                "combined_sha256": sha(combined),
                "combined_bytes": combined.stat().st_size,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def gallery_addendum():
    entries = [
        (
            "v2_01_training",
            "Training to the same loss target",
            "Natural workload, FP16, k=1,024. Fewer passes and lower warm training time at the paired validation-loss target.",
        ),
        (
            "v2_02_precision",
            "Precision changes the baseline",
            "Same absolute time scale. FP32's large ratio uses a slower FP32 baseline and does not imply the fastest absolute setup.",
        ),
        (
            "v2_03_search_tradeoff",
            "Where Flash finds more products",
            "Product recall changes as the number of searched buckets rises. Flash wins the one-bucket FP16 case in all five seeds.",
        ),
        (
            "v2_04_revival",
            "Revival depends on the data",
            "V1's isolated synthetic mode and V2's real product embeddings give different ablation outcomes. The panels use different datasets and metrics.",
        ),
    ]
    lines = [
        "## Version 2 addendum",
        "",
        "The original four V1 clips above are retained. Four new 14-second clips extend them.",
        "Use [the 56-second V2 video](../publishing/media/v2/v2_explainer.mp4) for the extension,",
        "or [the complete 108-second V1 + V2 video](../publishing/media/study_explainer_v1_v2.mp4)",
        "with [SRT captions](../publishing/media/study_explainer_v1_v2.srt).",
        "",
    ]
    for name, title, description in entries:
        lines += [
            f"### {title}",
            "",
            f"[![{description}](assets/animations/v2/{name}_poster.png)](assets/animations/v2/{name}.gif)",
            "",
            f"[GIF](assets/animations/v2/{name}.gif) · [MP4](../publishing/media/v2/{name}.mp4)",
            f"· [SRT](../publishing/media/v2/{name}.srt) · [VTT](../publishing/media/v2/{name}.vtt)",
            "",
            description,
            "",
        ]
    lines += [
        "Every V2 animation reveals completed measurements. No clip is an optimizer trajectory,",
        "and playback duration is not benchmark runtime. They use code-drawn shapes and text,",
        "rather than redistributing product-image pixels. MP4: 1080-square H.264/yuv420p,",
        "24fps. GIF: 640-square, looping; static 1080-square posters are also provided.",
        "",
        "[V2 media provenance and file hashes](assets/animations/v2/manifest.json)",
        "· [Full measured analysis](../experiments/v2_flash/analysis/REPORT.md)",
        "",
        "Regenerate V2 with the project-local environment:",
        "",
        "```powershell",
        ".\\scripts\\uv.ps1 run --frozen --extra vision --extra media python scripts/build_animations_v2.py",
        ".\\scripts\\uv.ps1 run --frozen --extra vision --extra media python scripts/build_publication_v2.py",
        "```",
        "",
    ]
    return "\n".join(lines)


COMMUNITY = """# Community contribution: what the two versions add

This is an independent benchmark and application study. It is useful to practitioners
who need to choose an optimizer, precision and search budget on consumer hardware.
It is not a new clustering algorithm or a claim that either library is universally better.

## Evidence another developer can reuse

- V1: geometry/size/initialization tests, a documented rare-mode stress case, CIFAR-10
  embeddings and representative-subset curation with random/full-data controls.
- V2: official Flash-KMeans versus e-means on product-image search, paired starts,
  five optimizer seeds, FP16/BF16/IEEE-FP32 controls and a fixed underrepresented category.
- Separate training-loss, training-runtime, exact-neighbor recovery and matching-product
  metrics, plus raw JSON, paired CSVs, source snapshots and uv lockfiles.
- Wins for both methods: e-means reached the loss target sooner; Flash completed equal
  low-precision passes faster and won several searches examining very few buckets.
- Eight captioned explanations and static scientific figures for teaching and review.

## What makes the scope defensible

The product-search counterexamples are independent measurements, not a newly discovered
theorem about the relation between clustering MSE and recall. The V1 rare-revival mechanism
was already reported in [FAISS #5907](https://github.com/facebookresearch/faiss/issues/5907).
The paper also discusses nearest-neighbor applications; this project adds a particular
product-identity workload and consumer-GPU/precision measurements rather than claiming
the first downstream retrieval evaluation.

There is one fixed image dataset, one frozen encoder and one laptop. Repeated seeds are
not independent datasets. Search intervals are exploratory and pointwise. Warm training
speedups exclude common embedding work, initialization, warmup and the budget sweep.
An underrepresented semantic category does not guarantee an isolated feature-space mode.

## A concrete way to contribute

Start with an external benchmark repository containing both versions and the measured
trade-offs. Others can add hardware, datasets or encoders through the same recorded
protocol, and compare results without changing the original evidence. Particularly
useful extensions are a metric-trained product encoder, more hardware, query-level
predictions for paired recall analysis, and equal-budget default/no-revival search.

If maintainers are interested, offer a small benchmark/example or documentation PR
with the reproduction command, package versions, arithmetic settings, shared-start
policy, data splits and raw measurements. A lower search recall in one configuration
is a benchmark observation, not automatically a library bug. Upstream acceptance is
not claimed. See the [FAISS contribution guidance](https://github.com/facebookresearch/faiss/blob/main/CONTRIBUTING.md)
and [Flash-KMeans](https://github.com/svg-project/flash-kmeans) before proposing changes.

[V1 report](../REPORT.md) · [V2 report](../experiments/v2_flash/analysis/REPORT.md)
· [V2 protocol](../experiments/v2_flash/PROTOCOL.md) · [Animations](ANIMATIONS.md)
"""


def publications(ctx):
    source = ROOT / "publishing/templates"
    (ROOT / "experiments/v2_flash/README.md").write_text(
        render((TEMPLATES / "EXPERIMENT_README.md.tmpl").read_text(encoding="utf-8"), ctx),
        encoding="utf-8",
    )
    v1_readme = render((source / "README.md.tmpl").read_text(encoding="utf-8"), ctx)
    notice = (
        "**Two completed experiment versions.** The original V1 study and animations are retained below. "
        "The [V2 addendum](#version-2-addendum-official-flash-kmeans-and-product-image-search) "
        "adds official Flash-KMeans, product-image search and all three precisions.\n\n"
        "## Version 1: original benchmark and curation study\n"
    )
    new_readme = (
        add_notice(v1_readme, notice)
        + "\n\n"
        + render((TEMPLATES / "README_ADDENDUM.md.tmpl").read_text(encoding="utf-8"), ctx)
    )
    (ROOT / "README.md").write_text(new_readme, encoding="utf-8")
    v1_report = render((source / "REPORT.md.tmpl").read_text(encoding="utf-8"), ctx)
    (ROOT / "REPORT.md").write_text(
        v1_report + "\n\n## Version 2 addendum\n\n"
        "The V1 evidence and conclusions above are retained. The extension compares official Flash-KMeans "
        "with e-means on product-image search, across FP16, BF16 and IEEE FP32.\n\n"
        "E-means reached the paired loss target faster in 60/60 cases; Flash completed equal "
        "low-precision passes faster and won several low-probe product-search comparisons. "
        "These use a different baseline and application from V1.\n\n"
        "[Read the complete V2 report, figures and limitations](experiments/v2_flash/analysis/REPORT.md).\n",
        encoding="utf-8",
    )
    v1_medium = render((source / "MEDIUM_POST.md.tmpl").read_text(encoding="utf-8"), ctx)
    medium_notice = (
        "*Updated with a V2 addendum. The original V1 benchmark and curation findings are "
        "retained, followed by the official Flash-KMeans/product-search extension. "
        "[Jump to V2](#v2-addendum-a-stronger-baseline-a-new-application-and-a-more-useful-answer).*\n\n"
        "## V1: the original benchmark and curation study\n"
    )
    (ROOT / "publishing/MEDIUM_POST.md").write_text(
        add_notice(v1_medium, medium_notice)
        + "\n\n"
        + render((TEMPLATES / "MEDIUM_ADDENDUM.md.tmpl").read_text(encoding="utf-8"), ctx),
        encoding="utf-8",
    )
    # Tell both stages as one plain-language story. Detailed measurements stay in
    # the article, README, figures and captioned animations.
    linkedin = render((TEMPLATES / "LINKEDIN_POST.txt.tmpl").read_text(encoding="utf-8"), ctx)
    if len(linkedin) > 3000:
        raise RuntimeError(f"LinkedIn draft exceeds the 3,000-character target: {len(linkedin)}")
    (ROOT / "publishing/LINKEDIN_POST.txt").write_text(linkedin, encoding="utf-8")
    (ROOT / "docs/ANIMATIONS.md").write_text(
        add_notice(
            original_text("docs/ANIMATIONS.md"),
            "V1's four original clips are retained. [V2 adds four more](#version-2-addendum); "
            "the [complete V1 + V2 video](../publishing/media/study_explainer_v1_v2.mp4) is 108 seconds.\n",
        )
        + "\n\n"
        + gallery_addendum(),
        encoding="utf-8",
    )
    (ROOT / "docs/COMMUNITY_CONTRIBUTION.md").write_text(COMMUNITY, encoding="utf-8")
    (ROOT / "results/INDEX.md").write_text(
        original_text("results/INDEX.md") + "\n\n## Version 2 addendum\n\n"
        "1,220 additional clustering fits; 140 additional search indexes, each tested at four settings. "
        "The original V1 study list above is unchanged.\n\n"
        "[V2 full report](../experiments/v2_flash/analysis/REPORT.md) · "
        "[Paired training CSV](../experiments/v2_flash/analysis/paired_crossings.csv) · "
        "[Paired search CSV](../experiments/v2_flash/analysis/paired_search.csv).\n",
        encoding="utf-8",
    )
    (ROOT / "publishing/PUBLISHING_GUIDE.md").write_text(
        add_notice(
            original_text("publishing/PUBLISHING_GUIDE.md"),
            "**V1 + V2 update:** both versions remain in the README and drafts. See the "
            "[new V2 instructions](#version-2-addendum-and-current-bundles) below before publishing.\n",
        )
        + """

## Version 2 addendum and current bundles

The README and Medium article retain V1 and append V2. The LinkedIn post tells both
stages as one plain-language story, with detailed metrics in the linked evidence and visuals.
The original publication files are preserved in `archives/v1-2026-11-21/protected-files.zip`;
the original V1 upload bundles remain in that local archive directory too.

Use `dist/e-means-github.zip` for the complete V1 + V2 repository upload and
`dist/e-means-social-media.zip` for both versions' media. The repository bundle excludes
datasets, environments, caches, worker logs/status and large centroid arrays. Raw fit/search
JSON, hashes, source snapshots, reports, figures and initial starts remain available.
V2 hash-backed evidence is included byte-for-byte; the bundle contains local path references
in some provenance records, which describe the original machine rather than installation requirements.

- LinkedIn: attach `publishing/media/study_explainer_v1_v2.mp4` (108 seconds) for both versions,
  or `publishing/media/v2/v2_explainer.mp4` (56 seconds) for a V2 follow-up. Matching SRT/VTT
  captions are supplied. The draft is checked against a 3,000-character target.
- Medium: keep the existing V1 section. Upload the four V2 GIFs at the addendum's marked
  positions, preserving their captions. A local Markdown/MP4 path does not upload itself.
  The draft's internal jump link is a reading aid for GitHub; use the heading navigation
  supported by the publication editor if needed.
- GitHub: the README retains V1 animations and adds V2 training/search GIFs. The gallery
  links the precision/revival clips and static PNG alternatives as well.

`GITHUB_REPO_URL` and `MEDIUM_ARTICLE_URL` remain explicit placeholders until you create
those destinations. Fill `publishing/links.json` and rebuild to insert both actual URLs:

```powershell
.\\scripts\\uv.ps1 run --frozen --extra vision --extra media python scripts/build_publication_v2.py
```

To regenerate V2 media first, run `scripts/build_animations_v2.py` in that same uv environment.
No benchmark is rerun by publication/media generation. No dependency is installed globally.
Original templates are in `publishing/templates/`; addendum templates are in its `v2/` folder.
The default publication entry point now appends V2 when its completed evidence is present.
The active LinkedIn template is `publishing/templates/v2/LINKEDIN_POST.txt.tmpl`;
edit it to keep changes across rebuilds. The original metric-heavy drafts remain archived.
""",
        encoding="utf-8",
    )
    original = original_text(".gitignore")
    (ROOT / ".gitignore").write_text(
        original + "\n# Version 2 large/runtime outputs\n"
        "experiments/v2_flash/results/comparison/centroids/\n"
        "experiments/v2_flash/results/comparison/logs/\n"
        "experiments/v2_flash/results/comparison/*.pid\n"
        "experiments/v2_flash/results/comparison/*.log\n"
        "experiments/v2_flash/results/comparison/worker.lock\n"
        "publishing/media/v2/render-status.json\n",
        encoding="utf-8",
    )
    return len(linkedin)


def package():
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    github, social = dist / "e-means-github.zip", dist / "e-means-social-media.zip"
    files = set()
    for folder in [
        "emeans_bench",
        "tests",
        "scripts",
        "gpu",
        "docs",
        "results",
        "publishing",
        "experiments/v2_flash",
    ]:
        for path in (ROOT / folder).rglob("*"):
            relative = path.relative_to(ROOT)
            if not path.is_file() or any(
                p.startswith(".") or p in {"__pycache__", "centroids", "logs"}
                for p in relative.parts
            ):
                continue
            if path.suffix in {".pyc", ".pid", ".log", ".lock"} and path.name != "uv.lock":
                continue
            if path.name in {
                "status.json",
                "render-status.json",
                "download_status.json",
                "build-status.json",
                "background-status.json",
                "animation-status.json",
            }:
                continue
            files.add(path)
    files.update(
        ROOT / p for p in ["README.md", "REPORT.md", "pyproject.toml", "uv.lock", ".gitignore"]
    )
    files.update([ARCHIVE / "manifest.json", ARCHIVE / "protected-files.zip"])
    with zipfile.ZipFile(github, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(ROOT).as_posix())
    media_files = set(
        path
        for path in files
        if path.relative_to(ROOT).parts[:2] == ("publishing", "media")
        or "docs/assets/animations" in path.as_posix()
        or path.name
        in {
            "LINKEDIN_POST.txt",
            "MEDIUM_POST.md",
            "PUBLISHING_GUIDE.md",
            "ANIMATIONS.md",
            "COMMUNITY_CONTRIBUTION.md",
        }
    )
    with zipfile.ZipFile(social, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(media_files):
            archive.write(path, path.relative_to(ROOT).as_posix())
    for bundle in [github, social]:
        with zipfile.ZipFile(bundle) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("Publication bundle CRC check failed")
    return github, social


def build():
    if (ROOT / "reproduce/run.py").exists():
        from build_release import build as current_release

        return current_release()
    preserve_v1()
    manifest_path = ROOT / "docs/assets/animations/v2/manifest.json"
    manifest = read(manifest_path)
    if manifest["status"] != "complete":
        raise RuntimeError("Render the V2 animations first")
    for asset in manifest["assets"]:
        for kind in ["gif", "mp4"]:
            if sha(ROOT / asset[kind]) != asset[kind + "_sha256"]:
                raise RuntimeError("V2 media hash mismatch")
    # Keep the exact input used for media provenance even if a later audit gains metadata.
    pinned_analysis = ROOT / "docs/assets/animations/v2/source_analysis.json"
    if not pinned_analysis.exists():
        if sha(ANALYSIS) != manifest["source_analysis_sha256"]:
            raise RuntimeError("Animation input changed; regenerate V2 media before packaging")
        pinned_analysis.write_bytes(ANALYSIS.read_bytes())
    if sha(pinned_analysis) != manifest["source_analysis_sha256"]:
        raise RuntimeError("Pinned animation evidence hash mismatch")
    combine_video()
    characters = publications(context())
    github, social = package()
    status = {
        "status": "built",
        "versions": ["v1", "v2"],
        "v1_fits": 2970,
        "v2_fits": 1220,
        "v1_curation_evaluations": 62,
        "v2_search_indexes": 140,
        "animation_clips": 8,
        "combined_video_seconds": 108,
        "linkedin_characters": characters,
        "github_bundle_bytes": github.stat().st_size,
        "social_bundle_bytes": social.stat().st_size,
        "v1_original_files_preserved": 531,
        "publication_urls": "explicit placeholders until links.json is filled",
    }
    (ROOT / "publishing/build-status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(json.dumps(status), flush=True)
    return status


if __name__ == "__main__":
    build()

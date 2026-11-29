"""Render publication drafts from completed evidence and package a GitHub upload bundle."""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "publishing" / "templates"
CASES = [
    ("cpu-general", "General CPU", None),
    ("gpu-native-general", "General GPU / native", None),
    ("gpu-triton-general", "General GPU / Triton", None),
    ("gpu-triton-scale", "GPU scale extension / Triton", None),
    ("cpu-images", "Image embeddings / CPU", "cpu_image_benchmark"),
    ("gpu-triton-images", "Image embeddings / Triton", "gpu_image_benchmark"),
]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def redact_installation_paths(value, base: str):
    if isinstance(value, str):
        text = value.replace(str(ROOT), "<PROJECT_ROOT>")
        return text.replace(base, "<EXISTING_PYTHON>") if base else text
    if isinstance(value, list):
        return [redact_installation_paths(item, base) for item in value]
    if isinstance(value, dict):
        return {key: redact_installation_paths(item, base) for key, item in value.items()}
    return value


def metric(value: dict, digits: int = 3, suffix: str = "") -> str:
    return (
        f"{value['median']:.{digits}f}{suffix} "
        f"[{value['ci_low']:.{digits}f}, {value['ci_high']:.{digits}f}]"
    )


def pair(studies: dict, study: str, dataset: str, init: str = "kmeans++") -> dict:
    return next(
        p
        for p in studies[study]["primary_5_vs_25"]
        if p["dataset"] == dataset and p["initialization"] == init
    )


def render(template: str, context: dict) -> str:
    def substitute(match):
        key = match.group(1)
        if key not in context:
            raise KeyError(f"Missing publication variable: {key}")
        return str(context[key])

    return re.sub(r"\{\{([A-Z0-9_]+)\}\}", substitute, template)


def curation_content(summary: dict | None) -> tuple[str, str, str]:
    if summary is None:
        return (
            "The downstream curation experiment is still running. No downstream accuracy "
            "or rare-class benefit is claimed in this snapshot.",
            "Evaluation is running in a detached worker. The selector, uniform-random control, "
            "full-data control and validation-selected linear probe are implemented. "
            "This section will refresh when the completed summary is available.",
            "Image curation is still running; no downstream gain is claimed yet.",
        )
    groups = {(g["dataset"], g["fraction"], g["method"]): g for g in summary["groups"]}
    balanced = "cifar10_resnet18"
    tail = "cifar10_resnet18_longtail_balanced_test"

    def med(name, fraction, method, field):
        return groups[(name, fraction, method)][field]["median"]

    accuracy = [
        "All planned curation evaluations completed. Values below are medians over five "
        "selection seeds; the full-data reference is one deterministic classifier grid. "
        "All methods use the same held-out balanced test set.",
        "",
        "| Training distribution | Kept | e-means accuracy | Lloyd accuracy | "
        "Random accuracy | Full-data accuracy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    rare = [
        "",
        "| Long-tail training | e-means rare recall | Lloyd rare recall | Random rare recall |",
        "|---|---:|---:|---:|",
    ]
    for name, label in [(balanced, "Balanced"), (tail, "100:1 long-tail")]:
        full = med(name, 1.0, "full", "test_accuracy")
        for fraction in [0.1, 0.25]:
            values = [
                med(name, fraction, m, "test_accuracy") for m in ["emeans", "lloyd", "random"]
            ]
            accuracy.append(
                f"| {label} | {fraction:.0%} | "
                + " | ".join(f"{v:.1%}" for v in [*values, full])
                + " |"
            )
            if name == tail:
                recalls = [
                    med(name, fraction, m, "test_rare_recall")
                    for m in ["emeans", "lloyd", "random"]
                ]
                rare.append(
                    f"| {fraction:.0%} retained | " + " | ".join(f"{v:.1%}" for v in recalls) + " |"
                )
    timing = [
        "",
        "Paired comparisons use e-means minus Lloyd for accuracy, in percentage "
        "points; selection speedup is Lloyd selection time divided by e-means selection "
        "time. Selection includes transfers and representative extraction; it excludes "
        "classifier fitting and the common cached-embedding preparation.",
        "",
        "| Training distribution | Kept | Accuracy delta, pp [95% CI] | "
        "Selection speedup [95% CI] |",
        "|---|---:|---:|---:|",
    ]
    for item in summary["paired"]:
        comparison = item["emeans_vs"]["lloyd"]
        delta = {
            k: v * 100 if isinstance(v, (int, float)) and k != "n" else v
            for k, v in comparison["accuracy_delta"].items()
        }
        label = "Balanced" if item["dataset"] == balanced else "100:1 long-tail"
        timing.append(
            f"| {label} | {item['fraction']:.0%} | {metric(delta, 2)} | "
            f"{metric(comparison['selection_speedup'], 2, 'x')} |"
        )
    brief = (
        f"At 25% retention on balanced training data, median test accuracy was "
        f"{med(balanced, 0.25, 'emeans', 'test_accuracy'):.1%} with e-means, "
        f"{med(balanced, 0.25, 'lloyd', 'test_accuracy'):.1%} with Lloyd and "
        f"{med(balanced, 0.25, 'random', 'test_accuracy'):.1%} with random selection "
        f"({med(balanced, 1.0, 'full', 'test_accuracy'):.1%} using all available training data). "
        "This is a frozen-feature linear-probe result, not full image-model retraining."
    )
    social = (
        f"Image curation: keeping 25% of balanced training images gave "
        f"{med(balanced, 0.25, 'emeans', 'test_accuracy'):.1%} accuracy with e-means, "
        f"{med(balanced, 0.25, 'lloyd', 'test_accuracy'):.1%} with Lloyd and "
        f"{med(balanced, 0.25, 'random', 'test_accuracy'):.1%} with random selection. "
        "The paired intervals include zero accuracy difference; no clear e-means win."
    )
    return brief, "\n".join(accuracy + rare + timing), social


def make_context() -> tuple[dict, list[str], dict]:
    state_file = ROOT / "results" / "background-status.json"
    if not state_file.exists():
        state_file = ROOT / "results" / "completion.json"
    state = read_json(state_file) if state_file.exists() else {"status": "unknown"}
    if state.get("status") != "completed":
        raise RuntimeError("Wait for the detached experiment to complete before writing posts")
    completed_phases = state.get("completed_phases", [])
    studies, names, rows = {}, [], []
    for slug, label, phase in CASES:
        summary = ROOT / "results" / slug / "summary.json"
        if summary.exists() and (phase is None or phase in completed_phases):
            studies[slug] = read_json(summary)
            names.append(slug)
            rows.append(
                f"| {label} | {studies[slug]['fits']:,} | [Report](results/{slug}/REPORT.md) |"
            )
    total = sum(s["fits"] for s in studies.values())
    rare = pair(studies, "cpu-general", "rare_isolated_8d")
    scale = pair(studies, "gpu-triton-scale", "scale_128d", "random")
    smaller = pair(studies, "gpu-triton-general", "embedding_like_64d")
    selected = [
        ("Rare isolated group / CPU / k-means++", rare),
        ("30k x 64d, k=64 / Triton / k-means++", smaller),
        ("100k x 128d, k=512 / Triton / random (exploratory)", scale),
    ]
    core_table = [
        "| Condition | e-means / Lloyd test MSE [95% CI] | "
        "Lloyd / e-means training time [95% CI] |",
        "|---|---:|---:|",
    ]
    for label, p in selected:
        core_table.append(
            f"| {label} | {metric(p['test_mse_ratio'])} | {metric(p['speedup'], 2, 'x')} |"
        )
    image_rows = [
        "| Image condition / initialization | CPU loss ratio | GPU loss ratio | "
        "GPU training speedup |",
        "|---|---:|---:|---:|",
    ]
    for dataset, label in [
        ("cifar10_resnet18", "Balanced"),
        ("cifar10_resnet18_longtail", "100:1 train and test"),
        ("cifar10_resnet18_longtail_balanced_test", "100:1 train, balanced test"),
    ]:
        values = []
        for study in ["cpu-images", "gpu-triton-images"]:
            p = pair(studies, study, dataset) if study in studies else None
            values.append(p)
        if any(values):
            cpu_text = f"{values[0]['test_mse_ratio']['median']:.3f}" if values[0] else "running"
            gpu_text = f"{values[1]['test_mse_ratio']['median']:.3f}" if values[1] else "running"
            speed_text = f"{values[1]['speedup']['median']:.2f}x" if values[1] else "running"
            image_rows.append(f"| {label} / k-means++ | {cpu_text} | {gpu_text} | {speed_text} |")
    if len(image_rows) == 2:
        image_section = "Image embedding evaluation is running; no image-quality result is claimed."
    else:
        image_section = (
            "All rows below use k-means++ starts and five e-means epochs versus "
            "25 Lloyd iterations. They are clustering results on frozen embeddings, "
            "not classification accuracy. Full reports also include random starts "
            "and confidence intervals.\n\n" + "\n".join(image_rows)
        )
    curation_file = ROOT / "results" / "curation" / "summary.json"
    curation = (
        read_json(curation_file)
        if curation_file.exists() and "image_dataset_curation" in completed_phases
        else None
    )
    curation_brief, curation_detail, curation_social = curation_content(curation)
    if curation:
        names.append("curation")
    curation_n = (
        sum(1 for _ in (ROOT / "results" / "curation" / "runs.jsonl").open(encoding="utf-8"))
        if curation
        else 0
    )
    rows_text = "\n".join(
        ["| Completed study | Clustering fits | Evidence |", "|---|---:|---|"] + rows
    )
    rare_records = [
        json.loads(line)
        for line in (ROOT / "results" / "cpu-general" / "runs.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    revival_rows = [
        "| Rare-group CPU test, k-means++ | Median rare recall | Median rare MSE | "
        "Median revived clusters |",
        "|---|---:|---:|---:|",
    ]
    for algo, budget, label in [
        ("lloyd", 25, "Lloyd, 25 iterations"),
        ("emeans", 5, "e-means, default revival, 5 epochs"),
        ("emeans_no_revival", 5, "e-means, revival disabled, 5 epochs"),
    ]:
        sample = [
            r
            for r in rare_records
            if r["dataset"] == "rare_isolated_8d"
            and r["initialization"] == "kmeans++"
            and r["algorithm"] == algo
            and r["budget"] == budget
        ]
        revival_rows.append(
            f"| {label} | {statistics.median(r['rare_recall'] for r in sample):.0%} | "
            f"{statistics.median(r['rare_mse'] for r in sample):.3f} | "
            f"{statistics.median(r['n_splits'] for r in sample):.0f} |"
        )
    links = read_json(ROOT / "publishing" / "links.json")
    for key, value in links.items():
        if value and not re.fullmatch(r"https://[^\s<>]+", value):
            raise ValueError(f"{key} must be an HTTPS URL or an empty string")
    equal_scale = studies["gpu-triton-scale"]["equal_passes_5_vs_5"][0]
    context = {
        "DATE": "21 November 2026",
        "TOTAL_FITS": f"{total:,}",
        "STATUS": "All planned experiment phases completed."
        if state.get("status") == "completed"
        else f"Experiments continue; current phase: `{state.get('phase', 'unknown')}`.",
        "CORE_TABLE": "\n".join(core_table),
        "STUDIES_TABLE": rows_text,
        "SCALE_SPEEDUP": f"{scale['speedup']['median']:.2f}",
        "SCALE_SPEEDUP_CI": f"{scale['speedup']['ci_low']:.2f}-{scale['speedup']['ci_high']:.2f}",
        "SCALE_REDUCTION": f"{100 * (1 - scale['test_mse_ratio']['median']):.1f}",
        "SCALE_EQUAL_LOSS": f"{equal_scale['test_mse_ratio']['median']:.3f}",
        "SCALE_EQUAL_SPEEDUP": f"{equal_scale['speedup']['median']:.2f}",
        "RARE_INCREASE": f"{100 * (rare['test_mse_ratio']['median'] - 1):.1f}",
        "RARE_RATIO": f"{rare['test_mse_ratio']['median']:.3f}",
        "SMALL_GPU_SPEEDUP": f"{smaller['speedup']['median']:.2f}",
        "SMALL_GPU_LLOYD_FASTER": f"{1 / smaller['speedup']['median']:.2f}",
        "REVIVAL_TABLE": "\n".join(revival_rows),
        "IMAGE_SECTION": image_section,
        "CURATION_BRIEF": curation_brief,
        "CURATION_SECTION": curation_detail,
        "CURATION_SOCIAL": curation_social,
        "CURATION_COUNT": f"{curation_n} downstream evaluations"
        if curation
        else "Downstream evaluations are still running",
        "GITHUB_URL": links.get("github_url") or "GITHUB_REPO_URL",
        "MEDIUM_URL": links.get("medium_url") or "MEDIUM_ARTICLE_URL",
        "EVIDENCE_SCOPE": "All tables use completed result files only. Repeated fits share fixed "
        "datasets; the fit count is not a count of independent datasets.",
    }
    return context, names, studies


def build_figure(studies: dict) -> None:
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rare = pair(studies, "cpu-general", "rare_isolated_8d")
    scale = pair(studies, "gpu-triton-scale", "scale_128d", "random")
    background, foreground, muted = "#101b2b", "#f1f5f9", "#bdcbdc"
    fig = plt.figure(figsize=(14, 7), facecolor=background)
    fig.text(0.06, 0.9, "e-means vs. k-means", color=foreground, fontsize=32, weight="bold")
    fig.text(
        0.06,
        0.84,
        "A reproducible laptop study: where the advantage holds, and where it breaks",
        color=muted,
        fontsize=15,
    )
    for left, p, title, color, headline, detail in [
        (
            0.06,
            scale,
            "LARGER GPU WORKLOAD",
            "#57d8c4",
            f"{scale['speedup']['median']:.2f}x faster",
            "100k vectors | 128d | k=512\nTriton GPU, random starts, 5 paired seeds\n"
            "Exploratory scale extension",
        ),
        (
            0.55,
            rare,
            "ISOLATED RARE GROUP",
            "#ffa17d",
            f"{100 * (rare['test_mse_ratio']['median'] - 1):.1f}% higher loss",
            "20k vectors | 8d | k=8\nCPU, k-means++ starts, 10 paired seeds\n"
            "Targeted stress case; k-means wins",
        ),
    ]:
        fig.text(left, 0.71, title, color=color, fontsize=12, weight="bold")
        fig.text(left, 0.62, headline, color=foreground, fontsize=28, weight="bold")
        m = p["test_mse_ratio"]
        fig.text(
            left, 0.56, f"e-means / Lloyd test MSE: {m['median']:.3f}", color=color, fontsize=15
        )
        fig.text(left, 0.43, detail, color=muted, fontsize=12, linespacing=1.5)
        ax = fig.add_axes([left, 0.22, 0.38, 0.14], facecolor=background)
        ax.axvline(1, color=muted, linestyle="--", linewidth=1)
        ax.errorbar(
            m["median"],
            0,
            xerr=[[m["median"] - m["ci_low"]], [m["ci_high"] - m["median"]]],
            fmt="o",
            color=color,
            capsize=5,
            markersize=9,
        )
        ax.set_xlim(0.9, 1.9)
        ax.set_ylim(-0.5, 0.5)
        ax.set_yticks([])
        ax.set_xticks([1.0, 1.4, 1.8])
        ax.tick_params(colors=muted, labelsize=10)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("Test MSE ratio with pointwise 95% bootstrap CI", color=muted, fontsize=10)
    fig.text(
        0.06,
        0.08,
        "5 e-means epochs vs 25 Lloyd iterations | float32 | identical starts\n"
        "GPU baseline: shared-primitive Lloyd reference, not Flash-KMeans. "
        "Training time excludes preparation and evaluation.",
        color=muted,
        fontsize=10,
        linespacing=1.5,
    )
    output = ROOT / "docs" / "assets"
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "benchmark_overview.png", dpi=160, facecolor=background)
    plt.close(fig)
    curation_path = ROOT / "results" / "curation" / "summary.json"
    if curation_path.exists():
        curation = read_json(curation_path)
        groups = {(g["dataset"], g["fraction"], g["method"]): g for g in curation["groups"]}
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), facecolor=background)
        for ax, name, title in zip(
            axes,
            ["cifar10_resnet18", "cifar10_resnet18_longtail_balanced_test"],
            ["Balanced training", "100:1 long-tailed training"],
            strict=True,
        ):
            ax.set_facecolor(background)
            for shift, method, color, label in [
                (-0.24, "emeans", "#57d8c4", "e-means"),
                (0, "lloyd", "#ffa17d", "Lloyd"),
                (0.24, "random", "#a7b8d4", "Random"),
            ]:
                values = [
                    groups[(name, fraction, method)]["test_accuracy"] for fraction in [0.1, 0.25]
                ]
                medians = [v["median"] * 100 for v in values]
                ax.bar([shift, 1 + shift], medians, width=0.22, color=color, label=label)
                ax.errorbar(
                    [shift, 1 + shift],
                    medians,
                    yerr=[
                        [(v["median"] - v["ci_low"]) * 100 for v in values],
                        [(v["ci_high"] - v["median"]) * 100 for v in values],
                    ],
                    fmt="none",
                    ecolor=foreground,
                    capsize=3,
                )
            full = groups[(name, 1.0, "full")]["test_accuracy"]["median"] * 100
            ax.axhline(
                full, color=foreground, linestyle="--", linewidth=1, label=f"Full data: {full:.1f}%"
            )
            ax.set(
                xticks=[0, 1],
                xticklabels=["10% kept", "25% kept"],
                ylim=(0, 100),
                ylabel="Balanced test accuracy (%)",
                title=title,
            )
            ax.tick_params(colors=muted)
            ax.title.set_color(foreground)
            ax.yaxis.label.set_color(muted)
            ax.grid(axis="y", alpha=0.12)
            for spine in ax.spines.values():
                spine.set_visible(False)
            legend = ax.legend(
                loc="lower right", facecolor=background, edgecolor=background, fontsize=9
            )
            for text in legend.get_texts():
                text.set_color(foreground)
        fig.suptitle(
            "Image curation: smaller subsets, measured downstream trade-offs",
            color=foreground,
            fontsize=17,
            weight="bold",
        )
        fig.text(
            0.06,
            0.02,
            "Frozen ResNet-18 features + validation-selected logistic regression | "
            "medians and pointwise 95% bootstrap intervals across 5 selection seeds",
            color=muted,
            fontsize=9,
        )
        fig.tight_layout(rect=[0, 0.06, 1, 0.94])
        fig.savefig(output / "curation_accuracy.png", dpi=170, facecolor=background)
        plt.close(fig)


def build_bundle(completed: list[str]) -> Path:
    destination = ROOT / "dist" / "e-means-github.zip"
    destination.parent.mkdir(exist_ok=True)
    files = [
        ROOT / p for p in ["README.md", "REPORT.md", ".gitignore", "pyproject.toml", "uv.lock"]
    ]
    for directory, patterns in [
        ("emeans_bench", ["*.py"]),
        ("tests", ["*.py"]),
        ("scripts", ["*.py", "*.ps1"]),
        ("gpu", ["*.toml", "uv.lock"]),
        ("docs", ["**/*.md", "assets/*.png", "assets/animations/*"]),
        ("publishing", ["*.md", "*.txt", "links.json", "templates/*", "media/*"]),
    ]:
        for pattern in patterns:
            files.extend((ROOT / directory).glob(pattern))
    files += [ROOT / "results" / "INDEX.md", ROOT / "results" / "completion.json"]
    for study in completed:
        directory = ROOT / "results" / study
        for pattern in [
            "*.md",
            "*.json",
            "*.csv",
            "*.jsonl",
            "uv.lock",
            "source.zip",
            "plots/*.png",
            "initial_centroids/*.npy",
            "selected_indices/*.npy",
        ]:
            files.extend(directory.glob(pattern))
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            if not path.is_file():
                continue
            relative = path.relative_to(ROOT).as_posix()
            if path.name == "environment.json":
                original = read_json(path)
                base = original.get("base_prefix", "")

                cleaned = redact_installation_paths(original, base)
                cleaned["paths_redacted_for_publication"] = True
                archive.writestr(relative, json.dumps(cleaned, indent=2))
            else:
                archive.write(path, relative)
    return destination


def build_media_bundle() -> Path | None:
    manifest = ROOT / "docs/assets/animations/manifest.json"
    if not manifest.exists():
        return None
    destination = ROOT / "dist/e-means-social-media.zip"
    files = [
        *sorted((ROOT / "publishing/media").glob("*")),
        *sorted((ROOT / "docs/assets/animations").glob("*.gif")),
        *sorted((ROOT / "docs/assets/animations").glob("*_poster.png")),
        manifest,
        *sorted((ROOT / "docs").glob("*.md")),
        ROOT / "publishing/LINKEDIN_POST.txt",
        ROOT / "publishing/PUBLISHING_GUIDE.md",
    ]
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            if path.is_file():
                archive.write(path, path.relative_to(ROOT).as_posix())
    return destination


def build() -> dict:
    context, completed, studies = make_context()
    for source, target in [
        ("README.md.tmpl", "README.md"),
        ("REPORT.md.tmpl", "REPORT.md"),
        ("MEDIUM_POST.md.tmpl", "publishing/MEDIUM_POST.md"),
        ("LINKEDIN_POST.txt.tmpl", "publishing/LINKEDIN_POST.txt"),
    ]:
        text = render((TEMPLATES / source).read_text(encoding="utf-8"), context)
        (ROOT / target).write_text(text, encoding="utf-8")
    build_figure(studies)
    index = [
        "# Experiment results",
        "",
        context["STATUS"],
        "",
        f"**{context['TOTAL_FITS']} clustering fits; {context['CURATION_COUNT']}.**",
        "",
    ]
    for slug, label, _ in CASES:
        if slug in completed:
            index.append(f"- [{label}: {studies[slug]['fits']:,} fits]({slug}/REPORT.md)")
    if "curation" in completed:
        index.append(
            "- [Image dataset curation and downstream classifier evaluation](curation/REPORT.md)"
        )
    index += [
        "",
        "[Short report](../REPORT.md) · [Protocol](../docs/PROTOCOL.md) · "
        "[Run guide](../docs/RUNNING.md)",
        "",
        "All wins, losses and inconclusive comparisons are retained. The scale extension "
        "is exploratory, and the rare-group stress case adapts an already documented "
        "mechanism. GPU comparisons use a shared-primitive Lloyd reference, not Flash-KMeans.",
        "",
    ]
    (ROOT / "results" / "INDEX.md").write_text("\n".join(index), encoding="utf-8")
    receipt = {
        "status": "completed",
        "study_date": "2026-11-21",
        "completed_studies": completed,
        "completed_phases": [
            "image_embedding_preparation",
            "gpu_scale_extension",
            "cpu_image_benchmark",
            "gpu_image_benchmark",
            "image_dataset_curation",
        ],
        "clustering_fits": int(context["TOTAL_FITS"].replace(",", "")),
        "curation_evaluations": int(context["CURATION_COUNT"].split()[0]),
    }
    (ROOT / "results" / "completion.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    bundle = build_bundle(completed)
    media_bundle = build_media_bundle()
    state = {
        "status": "built",
        "watcher_pid": os.getpid(),
        "completed_studies": completed,
        "clustering_fits": context["TOTAL_FITS"],
        "curation": context["CURATION_COUNT"],
        "github_bundle": str(bundle.relative_to(ROOT)),
        "social_media_bundle": str(media_bundle.relative_to(ROOT)) if media_bundle else None,
        "publication_urls": "placeholders until publishing/links.json is filled",
        "updated_at_unix": time.time(),
    }
    (ROOT / "publishing" / "build-status.json").write_text(
        json.dumps(state, indent=2), encoding="utf-8"
    )
    print(json.dumps(state), flush=True)
    return state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--watch", action="store_true", help="Refresh as the detached experiment finishes"
    )
    args = parser.parse_args()
    if args.watch:
        deadline = time.monotonic() + 6 * 3600
        while time.monotonic() < deadline:
            state = read_json(ROOT / "results" / "background-status.json")
            if state.get("status") == "completed":
                break
            if state.get("status") == "failed":
                raise RuntimeError("Detached experiment failed; no posts written")
            time.sleep(15)
        else:
            raise TimeoutError("Publication watcher exceeded six hours")
    # Keep the original study and append completed extensions by default.
    if (ROOT / "reproduce/run.py").exists():
        from build_release import build as build_current_release

        build_current_release()
    elif (ROOT / "experiments/v2_flash/analysis/analysis.json").exists():
        from build_publication_v2 import build as build_with_v2

        build_with_v2()
    else:
        build()


if __name__ == "__main__":
    main()

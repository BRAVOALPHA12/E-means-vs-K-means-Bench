"""Create a review report and static scientific figures from audited artifacts."""

# ruff: noqa: E402, E501 -- Agg must be set first; generated Markdown prose is unwrapped.

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
OUT = STUDY / "results"
ROOT = STUDY.parents[1]
FINDINGS = json.loads((HERE / "findings.json").read_text(encoding="utf-8"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cell_name(cell):
    ds, enc, precision, k = cell
    return f"{'SOP' if ds == 'sop' else 'Flowers102'} / {'DINOv2' if enc == 'dinov2_s14' else 'ResNet-18'} / {precision.upper()} / k={k}"


def example(cell, mode, budget):
    records = []
    for seed in range(10, 15):
        ds, enc, precision, k = cell
        path = OUT / "retrieval" / f"{ds}_{enc}_{precision}_k{k}_s{seed}.json"
        saved = read(path)
        row = saved["candidate_budgets" if mode == "candidate" else "latency_ceilings"][budget]
        if mode == "latency" and not row["both_test_deadlines_met"]:
            continue
        value = {"seed": seed}
        for method in ["flash", "emeans"]:
            r = row[method]
            value[method] = {
                "recall10": r["metrics"]["target_recall_at_10"] * 100,
                "gallery_distances": r["timing"]["mean_gallery_distances"],
            }
            if mode == "latency":
                value[method].update(nprobe=r["nprobe"], **r["latency"])
        records.append(value)
    return {
        "cell": cell,
        "mode": mode,
        "budget": budget,
        "seeds": records,
        "flash_recall10_mean": statistics.mean(r["flash"]["recall10"] for r in records),
        "emeans_recall10_mean": statistics.mean(r["emeans"]["recall10"] for r in records),
        "paired_difference_pp_median": statistics.median(
            r["emeans"]["recall10"] - r["flash"]["recall10"] for r in records
        ),
        "emeans_wins": sum(r["emeans"]["recall10"] > r["flash"]["recall10"] for r in records),
        "flash_wins": sum(r["emeans"]["recall10"] < r["flash"]["recall10"] for r in records),
    }


def build():
    examples = [
        example(*spec)
        for spec in [
            (["flowers102", "dinov2_s14", "bf16", 32], "candidate", "0.005"),
            (["flowers102", "resnet18", "fp16", 32], "candidate", "0.005"),
            (["sop", "dinov2_s14", "fp16", 1024], "candidate", "0.005"),
            (["sop", "resnet18", "fp16", 256], "latency", "0.1"),
            (["sop", "dinov2_s14", "fp16", 1024], "latency", "0.25"),
        ]
    ]
    selected = read(OUT / "selection.json")["pairs"]
    fit_records = {p.stem: read(p) for p in (OUT / "fits").glob("*.json")}
    fixed5 = defaultdict(lambda: Counter())
    for pair in selected:
        stem = pair["baseline"].rsplit("_flash_b", 1)[0]
        e, f = fit_records[stem + "_emeans_b5"], fit_records[stem + "_flash_b5"]
        group = "fp32" if pair["precision"] == "fp32" else "fp16_bf16"
        fixed5[group]["pairs"] += 1
        fixed5[group]["flash_faster"] += f["seconds"] < e["seconds"]
        fixed5[group]["emeans_lower_validation_loss"] += (
            e["validation"]["mse"] < f["validation"]["mse"]
        )
    epoch_counts = {
        dataset: dict(Counter(p["emeans_epochs"] for p in selected if p["dataset"] == dataset))
        for dataset in ["sop", "flowers102"]
    }
    candidate_cells = {}
    for dataset in ["sop", "flowers102"]:
        candidate_cells[dataset] = {}
        for budget in ["0.005", "0.01", "0.02", "0.05", "0.1"]:
            values = [
                r
                for r in FINDINGS["retrieval"]
                if r["cell"][0] == dataset and r["mode"] == "candidate" and r["budget"] == budget
            ]
            differences = [r["paired_difference_pp_median"] for r in values]
            candidate_cells[dataset][budget] = {
                "emeans": sum(v > 1e-9 for v in differences),
                "flash": sum(v < -1e-9 for v in differences),
                "tie": sum(abs(v) <= 1e-9 for v in differences),
                "min_pp": min(differences),
                "max_pp": max(differences),
            }
    latency = {}
    for budget in ["0.1", "0.25", "0.5"]:
        values = [
            r for r in FINDINGS["retrieval"] if r["mode"] == "latency" and r["budget"] == budget
        ]
        latency[budget] = sum(v["eligible"] for v in values)
    overview = {
        "fixed5": dict(fixed5),
        "epoch_counts": epoch_counts,
        "candidate_condition_counts": candidate_cells,
        "both_latency_deadlines_met": latency,
        "examples": examples,
        "timed_fit_calls_seconds_sum": sum(sum(r["seconds_calls"]) for r in fit_records.values()),
    }
    (HERE / "overview.json").write_text(json.dumps(overview, indent=2), encoding="utf-8")

    lines = [
        "# V2.1 reviewed findings",
        "",
        "Completed 29 November 2026, 19:55 IST. This report analyzes the completed run without changing its frozen protocol, raw results or publications.",
        "",
        "## Plain-language findings",
        "",
        "E-means usually builds a comparable clustering solution with fewer passes and less warmed GPU time on product embeddings. Flash often finds slightly more relevant images when the number of gallery distances is fixed. Encoder choice is a major driver of retrieval quality on these images. Small Flowers fits expose limits to a universal e-means speed or loss claim.",
        "",
        "The audit verified all source/input/publication hashes, all 840 centroid hashes, all 120 selected pairs and all 120 prediction-archive hashes. It recomputed 3,443 prediction sets and 2,457 latency-summary checks, and checked 3,600 measured gallery-distance counters. No mismatches were found. These checks validate saved artifacts; they do not establish statistical significance or prove freedom from implementation defects.",
        "",
        "## What ran",
        "",
        "| Item | SOP | Flowers102 |",
        "|---|---:|---:|",
        "| Total images | 120,053 | 8,189 |",
        "| Fit | 53,597 | 1,020 |",
        "| Model-selection validation | 5,954 | 510 |",
        "| Independent clustering test | 2,654 images / 500 identities | 510 images |",
        "| Search calibration queries | 500 | 102 |",
        "| Final retrieval queries | 3,000 | 510 |",
        "| Gallery | 54,348 | 5,537 |",
        "| k | 256, 1,024 | 32, 64 |",
        "| Target label | Product identity | Flower category |",
        "",
        "Both datasets used ResNet-18 (512 dimensions) and DINOv2-S/14 (384 dimensions), five shared initialization seeds, FP16/BF16/IEEE FP32, Flash budgets 5/25, and e-means budgets 1/2/3/5/10. Four feature spaces × two k × three precisions × five seeds × seven budgets = 840 configurations. Each selected cell compares Flash@25 with validation-selected e-means, making 120 pairs and 240 retrieval indexes.",
        "",
        "The detached campaign took 94.6 minutes (18:20–19:55 IST), including downloads, checks, extraction, fresh worker startup and analysis. New feature preparation took 11.3 minutes; the 840-fit stage took 53.1 minutes; retrieval took 24.3 minutes. These campaign times include overhead excluded from the warmed per-fit numbers.",
        "",
        "## Clustering: all 24 conditions",
        "",
        "Speedup is the median of paired Flash-time/e-means-time ratios, conditional on reaching the validation target. Values above one favor e-means. Test loss is independently evaluated; negative percentage differences favor e-means. Target misses use a declared 10-epoch fallback for test/retrieval but never count as target speedup wins.",
        "",
        "| Dataset / encoder / precision / k | Target reached | Reached and faster | Median target speedup | Median independent-test MSE change, E vs Flash |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in FINDINGS["training"]:
        lines.append(
            f"| {cell_name(r['cell'])} | {r['crossed']}/5 | {r['crossed_and_faster']}/5 | {r['target_speedup_median']:.3f}x | {(r['test_mse_ratio_median'] - 1) * 100:+.3f}% |"
        )
    lines += [
        "",
        "SOP: 60/60 reached the target, 59/60 were faster; independent-test loss favored e-means in 41/60 pairs. Flowers: 54/60 reached, 42/60 reached sooner; independent-test loss favored e-means in 45/60 pairs. These are repeated conditions on fixed data, not independent population samples.",
        "",
        "All six target misses are Flowers + DINOv2, seed 12, across two k and three precision modes. They represent two repeated initializations across precision modes. At the fixed 10-epoch fallback, their validation MSE is 0.82–1.30% above Flash@25 and test MSE is 0.70–1.53% above it. The remaining seeds do not establish guaranteed convergence by ten epochs.",
        "",
        "A clear timing loss for e-means is Flowers / ResNet-18 / FP16 / k=32: Flash@25 has median warm time 21.14 ms versus 23.28 ms for selected e-means. Flash was faster in all five seeds, although e-means had lower independent test loss. A larger case is SOP / ResNet-18 / FP16 / k=1,024: 170.47 ms for Flash versus 43.66 ms for selected e-means, with a 3.904x median paired speedup.",
        "",
        "### Equal-pass control",
        "",
        f"At five passes each, Flash was faster in {fixed5['fp16_bf16']['flash_faster']}/{fixed5['fp16_bf16']['pairs']} FP16/BF16 pairs. E-means had lower validation loss in {fixed5['fp16_bf16']['emeans_lower_validation_loss']}/{fixed5['fp16_bf16']['pairs']} of those pairs. FP32 Flash was faster in {fixed5['fp32']['flash_faster']}/{fixed5['fp32']['pairs']} pairs. Equal passes and equal target quality answer different questions.",
        "",
        "### Cost beyond the fit",
        "",
        "Add GPU upload and CPU index construction to the selected-fit cost; keep feature extraction and search separate. This excludes warmup/compilation, feature extraction, application I/O and the cost of trying all budgets. Index-add costs are observational timings rather than a repeated dedicated build benchmark. Index construction inherits the current FAISS thread setting (both methods within a pair share it); this setting can change between pairs, unlike explicitly controlled search timings. Treat the combined cost figures as indicative.",
        "",
        "| Feature space | FP16/BF16 fit + upload + build speedup range across condition medians |",
        "|---|---:|",
    ]
    for dataset in ["sop", "flowers102"]:
        for encoder in ["resnet18", "dinov2_s14"]:
            values = [
                r["fit_upload_build_speedup_median"]
                for r in FINDINGS["training"]
                if r["cell"][0] == dataset and r["cell"][1] == encoder and r["cell"][2] != "fp32"
            ]
            lines.append(f"| {dataset} / {encoder} | {min(values):.3f}–{max(values):.3f}x |")
    lines += [
        "",
        "## Retrieval at the same candidate budget",
        "",
        "Each search examines exactly B gallery vectors: SOP budgets 272/544/1,087/2,718/5,435; Flowers budgets 28/56/111/277/554. All centroids are routed with nprobe=k, and native max_codes caps are verified. Centroid comparisons and other costs are excluded from B, so this is equal gallery-distance work, not equal total time.",
        "",
        "| Dataset | Gallery fraction | Conditions with E / Flash / tied median R@10 | Range of paired median differences, E − Flash (pp) |",
        "|---|---:|---:|---:|",
    ]
    for dataset, budgets in candidate_cells.items():
        for budget, row in budgets.items():
            lines.append(
                f"| {dataset} | {float(budget) * 100:g}% | {row['emeans']} / {row['flash']} / {row['tie']} | {row['min_pp']:+.3f} to {row['max_pp']:+.3f} |"
            )
    lines += [
        "",
        "These are descriptive medians over five optimizer seeds. They are not corrected hypothesis tests. Recall at large candidate budgets often converges; the small Flowers DINOv2 query set can approach a 100% category-hit ceiling.",
        "",
        "## Concrete search examples",
        "",
        "Recall columns below are means across eligible paired seeds. The difference column is the median of paired differences, so it need not equal the difference between the two means. Examples were selected after inspecting results and are illustrations, not a preregistered primary outcome.",
        "",
        "| Condition | Budget | Flash mean R@10 | E mean R@10 | Paired median difference, pp | E / Flash seed wins |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for e in examples:
        label = "0.5% gallery" if e["mode"] == "candidate" else e["budget"] + " ms p95 ceiling"
        lines.append(
            f"| {cell_name(e['cell'])} | {label} | {e['flash_recall10_mean']:.3f}% | {e['emeans_recall10_mean']:.3f}% | {e['paired_difference_pp_median']:+.3f} | {e['emeans_wins']} / {e['flash_wins']} |"
        )
    lines += [
        "",
        "## Shared latency ceilings",
        "",
        "Choices use calibration queries only, a fixed nprobe grid and 90% p95 headroom. Both methods must meet the final held-out p95 ceiling to qualify for a quality comparison. This matches an allowance; it does not make their observed response times identical. At 0.1 / 0.25 / 0.5 ms, both methods met test deadlines in 112/120, 116/120 and 120/120 pairs respectively.",
        "",
        "The +8.167 pp example uses SOP / ResNet-18 / FP16 / k=256 at a 0.1 ms ceiling. E-means used nprobe=2 in four seeds while Flash used nprobe=1 in all five. E-means test p95 was roughly 0.058–0.094 ms; Flash was roughly 0.055–0.065 ms. This is a feasible-setting/grid effect under the chosen ceiling, not evidence that e-means is always faster or wins at identical observed latency. Threshold crossings, headroom, laptop noise and the coarse nprobe grid affect these outcomes.",
        "",
        "| Pair | Ceiling ms | Method | Calibration feasible | Held-out p95 ms |",
        "|---|---:|---|---|---:|",
    ]
    for r in FINDINGS["deadline_failures"]:
        measured = "not evaluated" if r["test_p95_ms"] is None else f"{r['test_p95_ms']:.6f}"
        lines.append(
            f"| {r['pair']} | {r['limit_ms']} | {r['method']} | {r['calibration_feasible']} | {measured} |"
        )
    lines += [
        "",
        "## Encoder comparison using exact flat search",
        "",
        "This comparison removes the clustering index entirely and uses the same evaluation queries/gallery within each dataset. It measures the representation's retrieval quality on these fixed images, without identifying whether architecture, pretraining data or preprocessing caused a change.",
        "",
        "| Dataset | Encoder | Exact R@1 | Exact R@10 |",
        "|---|---|---:|---:|",
    ]
    for r in FINDINGS["encoders"]:
        lines.append(
            f"| {r['dataset']} | {r['encoder']} | {100 * r['exact_retrieval']['target_recall_at_1']:.3f}% | {100 * r['exact_retrieval']['target_recall_at_10']:.3f}% |"
        )
    lines += [
        "",
        "DINOv2 increases SOP exact R@10 by 3.70 pp and Flowers exact R@10 by 6.47 pp. Its Flowers R@1 rises by 21.37 pp. The 100% Flowers R@10 result is a category-hit result on 510 fixed queries, not perfect classification or universal flower recognition. Pretraining overlap has not been audited.",
        "",
        "## Relationship to the paper",
        "",
        "The [original paper](https://arxiv.org/abs/2611.09501) reports beating Lloyd@25 loss in 1.4–2.6 epochs, with 10–45x GPU speedups on its embedding workloads. Our paired target mechanism tests the same type of claim on different data, hardware and a discrete integer grid. The official FAISS implementation and Flash 0.3.1 are used; this is not an exact reproduction of all paper benchmarks.",
        "",
        "| Dataset | Encoder | k | BF16 E vs FP16 Flash target reached | Median target speedup |",
        "|---|---|---:|---:|---:|",
    ]
    for r in FINDINGS["paper_like_bf16_emeans_vs_fp16_flash"]:
        lines.append(
            f"| {r['dataset']} | {r['encoder']} | {r['k']} | {r['crossed']}/5 | {r['speedup_median']:.3f}x |"
        )
    lines += [
        "",
        "The local results support an advantage in passes to comparable loss on SOP, with a paper-like mixed-precision speedup of 1.59–4.12x across condition medians. They do not reproduce a general 10–45x wall-clock gain. IEEE FP32 has larger 7.06–17.01x gains on SOP; those compare FP32 implementations rather than each method's fastest reduced-precision configuration. Flowers adds concrete failures and overhead-sensitive cases. These observations limit transfer of the headline rather than refute the paper's reported measurements on its own workloads.",
        "",
        "## Technical details and limits",
        "",
        "Hardware: NVIDIA RTX 3060 Laptop GPU, 6 GiB, Windows; PyTorch 2.9.1+cu128, CUDA 12.8, torchvision 0.24.1+cu128, FAISS CPU 1.16.0, Flash-KMeans 0.3.1, triton-windows 3.5.1.post24 and NumPy 2.2.6. Environment and caches remain project-local; no system installation is performed.",
        "",
        "Embeddings are frozen FP32, without AMP/TF32, L2-normalized. ResNet uses ImageNet1K V1 and bilinear resize 256 / crop 224; DINOv2-S/14 uses bicubic resize 256 / crop 224 and CLS features, source revision 7764ea0f912e53c92e82eb78a2a1631e92725fc8, optional xFormers disabled. SOP ResNet embeddings alone are reused; all clustering timings are new.",
        "",
        "Clustering: same initial source rows within paired cells; default revival policy; throughput batch law; no early exit in Flash. E-means retains FP32 input/state with reduced-precision assignment casts; Flash keeps requested input/centroid dtype. FP32 uses IEEE Triton operations and TF32 off. The scoring path ranks centers in FP32 and sums squared residuals in FP64. Loss is mean squared Euclidean vector distance, not classification accuracy or per-coordinate MSE. Raw losses are only comparable within a feature space.",
        "",
        "Each fit has a fresh subprocess, warmup and up to three synchronized timing calls; one call is used if the first lasts at least two seconds. Median timing excludes warmup, upload, common scoring, feature extraction and index construction. Time-to-target is the first independently fitted grid budget meeting validation MSE, not a continuous convergence trace. Test loss is scored only after model selection is saved. No clustering-test or final query outcomes select the model.",
        "",
        "Search: CPU IVFFlat indexes from saved centroids without retraining, FP32 L2. Target R@10 means at least one same-label image among ten returned results; exact-neighbor ANN recall@10 instead counts overlap with flat-search neighbors. Save R@1, target R@10, macro-category/per-category values and missing slots. Query timings use one CPU thread, 20 warmups and three randomized passes over up to 200 calibration/512 evaluation queries (102/510 for Flowers). Batch throughput uses four threads and three repeats. Query times exclude image encoding, network and service queuing.",
        "",
        "SOP queries use identities absent from training and excluded from both previous studies' query identities. The independent clustering-test identities are excluded from retrieval. Flowers shares category labels across disjoint image splits by design. Domain and dataset scale change together, k differs, and encoder architecture/pretraining/preprocessing change together. This run does not add a new long-tail or rare-class retention intervention. V1/V2 retain their separate evidence on those topics.",
        "",
        "Only one laptop GPU/CPU setup, two datasets and five optimizer seeds were evaluated. No independent external reproduction or multiple-testing correction is claimed. Avoid interpreting a seed-win count as population confidence, small MSE differences as necessarily significant, or the largest selected example as a universal advantage.",
        "",
        "## Artifacts",
        "",
        "- [Frozen protocol](../PROTOCOL.md), [plan](../plan.json), [run manifest](../results/run_manifest.json).",
        "- [Audit](audit.json), [derived findings](findings.json), [compact overview](overview.json).",
        "- [Original exhaustive results table](../results/REPORT.md), [raw training CSV](../results/training.csv), [raw retrieval CSV](../results/retrieval.csv).",
        "- Figures are included below and exported individually as PNG and SVG.",
        "",
        "![Clustering speed](training_speed.png)",
        "",
        "![Candidate budget effects](candidate_budgets.png)",
        "",
        "![Exact retrieval by encoder](encoder_quality.png)",
        "",
    ]
    (HERE / "DETAILED_FINDINGS.md").write_text("\n".join(lines), encoding="utf-8")
    plots()
    compact = {
        "fixed5": dict(fixed5),
        "epoch_counts": epoch_counts,
        "candidate_condition_counts": candidate_cells,
        "both_latency_deadlines_met": latency,
        "examples": [{k: v for k, v in e.items() if k != "seeds"} for e in examples],
    }
    print(json.dumps(compact, indent=2))


def plots():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    colors = {"fp16": "#2563eb", "bf16": "#08916f", "fp32": "#a044b5"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, (dataset, encoder) in zip(
        axes.flat,
        [
            ("sop", "resnet18"),
            ("sop", "dinov2_s14"),
            ("flowers102", "resnet18"),
            ("flowers102", "dinov2_s14"),
        ],
        strict=True,
    ):
        for offset, precision in enumerate(["fp16", "bf16", "fp32"]):
            rows = sorted(
                [r for r in FINDINGS["training"] if r["cell"][:3] == [dataset, encoder, precision]],
                key=lambda r: r["cell"][3],
            )
            positions = np.arange(len(rows)) + (offset - 1) * 0.25
            values = [r["target_speedup_median"] for r in rows]
            ax.bar(positions, values, width=0.23, color=colors[precision], label=precision.upper())
            for x, y, row in zip(positions, values, rows, strict=True):
                ax.annotate(
                    f"{y:.2f}x\n{row['crossed']}/5",
                    (x, y),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
        ax.axhline(1, color="#444444", linewidth=1, linestyle="--")
        ax.set_xticks(np.arange(2), [r["cell"][3] for r in rows])
        ax.set_xlabel("Number of clusters (k)")
        ax.set_ylabel("Flash time / e-means time")
        ax.set_title(
            f"{dataset.upper()} · {'ResNet-18' if encoder == 'resnet18' else 'DINOv2-S/14'}"
        )
        ax.set_ylim(0, 20 if dataset == "sop" else 3)
        ax.legend(fontsize=8)
    fig.suptitle(
        "V2.1: warmed fit speed at the Flash@25 validation-loss target\nLabels: median paired speedup and target attainment; uncrossed fits excluded from speedup",
        fontsize=12,
    )
    fig.savefig(HERE / "training_speed.png", dpi=180)
    fig.savefig(HERE / "training_speed.svg")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, (dataset, encoder) in zip(
        axes.flat,
        [
            ("sop", "resnet18"),
            ("sop", "dinov2_s14"),
            ("flowers102", "resnet18"),
            ("flowers102", "dinov2_s14"),
        ],
        strict=True,
    ):
        for precision in ["fp16", "bf16", "fp32"]:
            for k in sorted(
                {r["cell"][3] for r in FINDINGS["training"] if r["cell"][:2] == [dataset, encoder]}
            ):
                rows = sorted(
                    [
                        r
                        for r in FINDINGS["retrieval"]
                        if r["cell"] == [dataset, encoder, precision, k]
                        and r["mode"] == "candidate"
                    ],
                    key=lambda r: float(r["budget"]),
                )
                ax.plot(
                    [float(r["budget"]) * 100 for r in rows],
                    [r["paired_difference_pp_median"] for r in rows],
                    color=colors[precision],
                    linestyle="-" if k in [32, 256] else "--",
                    marker="o",
                    markersize=3,
                    label=f"{precision}, k={k}",
                )
        ax.axhline(0, color="#444444", linewidth=1)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
        ax.set_xlabel("Gallery vectors examined (%)")
        ax.set_ylabel("Median paired R@10 change (pp)")
        ax.set_title(
            f"{dataset.upper()} · {'ResNet-18' if encoder == 'resnet18' else 'DINOv2-S/14'}"
        )
        ax.set_ylim(-3.3, 3.3)
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle(
        "V2.1: retrieval under equal measured gallery-distance budgets\nPositive favors e-means; negative favors Flash. Five-seed medians, no significance claim.",
        fontsize=12,
    )
    fig.savefig(HERE / "candidate_budgets.png", dpi=180)
    fig.savefig(HERE / "candidate_budgets.svg")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    for ax, dataset in zip(axes, ["sop", "flowers102"], strict=True):
        rows = [r for r in FINDINGS["encoders"] if r["dataset"] == dataset]
        for offset, metric in enumerate(["target_recall_at_1", "target_recall_at_10"]):
            x = np.arange(2) + (offset - 0.5) * 0.34
            values = [r["exact_retrieval"][metric] * 100 for r in rows]
            ax.bar(
                x,
                values,
                width=0.32,
                label="R@1" if offset == 0 else "R@10",
                color="#2563eb" if offset == 0 else "#08916f",
            )
            for position, y in zip(x, values, strict=True):
                ax.annotate(
                    f"{y:.2f}%",
                    (position, y),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                )
        ax.set_xticks([0, 1], ["ResNet-18", "DINOv2-S/14"])
        ax.set_ylim(0, 112)
        ax.set_ylabel("Queries with a relevant image (%)")
        ax.set_title("SOP: product identity" if dataset == "sop" else "Flowers102: category")
        ax.legend(loc="lower right")
    fig.suptitle(
        "Exact flat search isolates the representation from clustering\nSame fixed evaluation images; encoder factor includes pretraining and preprocessing.",
        fontsize=12,
    )
    fig.savefig(HERE / "encoder_quality.png", dpi=180)
    fig.savefig(HERE / "encoder_quality.svg")
    plt.close(fig)


if __name__ == "__main__":
    build()

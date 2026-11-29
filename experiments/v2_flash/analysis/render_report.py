"""Render measured analysis into a Markdown report and standalone scientific figures."""

import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RESULTS = STUDY / "results" / "comparison"
os.environ["MPLCONFIGDIR"] = str(STUDY / ".cache" / "matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"fp16": "#176B87", "bf16": "#D17915", "fp32": "#7952B3"}
PRECISIONS = ["fp16", "bf16", "fp32"]
WORKLOADS = ["natural", "category_long_tail"]
LABELS = {
    "natural": "Natural training distribution",
    "category_long_tail": "Underrepresented category",
}


def save(fig, name):
    fig.savefig(HERE / (name + ".png"), dpi=190, bbox_inches="tight", facecolor="white")
    fig.savefig(HERE / (name + ".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figures(data):
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#334155",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharey=True)
    for ax, workload in zip(axes, WORKLOADS, strict=True):
        for i, precision in enumerate(PRECISIONS):
            rows = [
                r
                for r in data["crossing_groups"]
                if r["precision"] == precision and r["workload"] == workload
            ]
            values = [r["speedup"]["value"] for r in rows]
            x = np.arange(2) + (i - 1) * 0.25
            errors = np.array(
                [
                    [r["speedup"]["value"] - r["speedup"]["ci95_seed_bootstrap"][0] for r in rows],
                    [r["speedup"]["ci95_seed_bootstrap"][1] - r["speedup"]["value"] for r in rows],
                ]
            )
            ax.bar(
                x,
                values,
                width=0.23,
                color=COLORS[precision],
                label=precision.upper(),
                yerr=errors,
                capsize=3,
            )
            for at, value, upper_error in zip(x, values, errors[1], strict=True):
                ax.text(at, value + upper_error + 0.35, f"{value:.2f}x", ha="center", fontsize=9)
        ax.set_xticks([0, 1], ["256 clusters", "1,024 clusters"])
        ax.axhline(1, color="#555555", linewidth=0.8, linestyle="--")
        ax.set_title(LABELS[workload])
        ax.set_ylim(0, 22)
        ax.grid(axis="y", alpha=0.15)
    axes[0].set_ylabel("Flash@25 time / e-means time to validation target")
    axes[1].legend(frameon=False)
    fig.suptitle(
        "E-means reached the loss target faster in all 60 paired cases", fontsize=15, y=1.04
    )
    fig.text(
        0.5,
        -0.025,
        "Median of five seeds; pointwise 95% seed bootstrap intervals. Warm GPU training only.\n"
        "Each bar uses a baseline in the same precision; "
        "FP32 ratios do not mean faster absolute training.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, "matched_quality_speedups")

    fits = [json.loads(path.read_text()) for path in (RESULTS / "fits").glob("*.json")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    for row_index, workload in enumerate(WORKLOADS):
        for column, precision in enumerate(PRECISIONS):
            ax = axes[row_index, column]
            baseline = {
                r["seed"]: r["validation"]["mse"]
                for r in fits
                if r["workload"] == workload
                and r["k"] == 1024
                and r["method"] == "flash_" + precision
                and r["budget"] == 25
            }
            for algorithm, color, marker in [
                ("flash", "#475569", "s"),
                ("emeans", COLORS[precision], "o"),
            ]:
                rows = [
                    r
                    for r in fits
                    if r["workload"] == workload
                    and r["k"] == 1024
                    and r["method"] == algorithm + "_" + precision
                ]
                budgets = sorted({r["budget"] for r in rows})
                x, y = [], []
                for budget in budgets:
                    group = [r for r in rows if r["budget"] == budget]
                    x.append(np.median([r["seconds"] * 1000 for r in group]))
                    y.append(
                        np.mean(
                            [
                                100 * (r["validation"]["mse"] / baseline[r["seed"]] - 1)
                                for r in group
                            ]
                        )
                    )
                ax.plot(
                    x,
                    y,
                    "-",
                    marker=marker,
                    markersize=4,
                    color=color,
                    label="Flash-KMeans" if algorithm == "flash" else "e-means",
                )
            ax.axhline(0, color="#777777", linestyle="--", linewidth=1)
            ax.set_xscale("log")
            ax.set_title(f"{LABELS[workload]} | {precision.upper()}", fontsize=11)
            ax.set_xlabel("Median warm GPU training time (ms)")
            ax.grid(alpha=0.15)
            if column == 0:
                ax.set_ylabel("Validation MSE change vs paired Flash@25 (%)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Quality versus training cost at 1,024 clusters", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "training_tradeoffs")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharey=True)
    for ax, workload in zip(axes, WORKLOADS, strict=True):
        for precision in PRECISIONS:
            rows = sorted(
                [
                    r
                    for r in data["search_groups"]
                    if r["precision"] == precision and r["workload"] == workload and r["k"] == 1024
                ],
                key=lambda r: r["nprobe"],
            )
            x = np.arange(4)
            y = [r["product_recall_at_10_delta_pp"]["value"] for r in rows]
            interval = np.array(
                [r["product_recall_at_10_delta_pp"]["ci95_seed_bootstrap"] for r in rows]
            )
            ax.plot(x, y, "o-", color=COLORS[precision], label=precision.upper())
            ax.fill_between(x, interval[:, 0], interval[:, 1], color=COLORS[precision], alpha=0.10)
        ax.axhline(0, color="#555555", linewidth=1)
        ax.set_xticks(range(4), ["1", "4", "16", "64"])
        ax.set_xlabel("Number of IVF buckets searched (nprobe)")
        ax.set_title(LABELS[workload])
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("e-means minus Flash product recall@10 (pp)")
    axes[1].legend(frameon=False)
    fig.suptitle(
        "Lower clustering loss did not guarantee better product search", fontsize=15, y=1.04
    )
    fig.text(
        0.5,
        -0.02,
        "1,024 clusters; paired mean over five seeds. "
        "Shading: pointwise 95% seed bootstrap intervals.\n"
        "Below zero favors Flash-KMeans. Each method searches the same number of buckets, "
        "with potentially different list sizes.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, "product_search_differences")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharey=True)
    for row_index, workload in enumerate(WORKLOADS):
        for column, k in enumerate([256, 1024]):
            ax = axes[row_index, column]
            for precision in PRECISIONS:
                rows = sorted(
                    [
                        r
                        for r in data["search_groups"]
                        if r["precision"] == precision and r["workload"] == workload and r["k"] == k
                    ],
                    key=lambda r: r["nprobe"],
                )
                for algorithm, marker, style in [("flash", "s", "--"), ("emeans", "o", "-")]:
                    x = [r[f"median_{algorithm}_batch_seconds"] * 1000 / 3000 for r in rows]
                    y = [100 * r[f"{algorithm}_product_recall_at_10"] for r in rows]
                    ax.plot(
                        x,
                        y,
                        marker=marker,
                        linestyle=style,
                        color=COLORS[precision],
                        label=f"{algorithm} {precision.upper()}",
                    )
            ax.axhline(
                100 * data["exact_search_reference"]["product_recall_at_10"],
                color="#64748b",
                linewidth=1,
                linestyle=":",
            )
            ax.set_xscale("log")
            ax.set_xlabel("Amortized batch search time (ms/query)")
            ax.set_title(f"{LABELS[workload]} | {k:,} clusters", fontsize=11)
            ax.grid(alpha=0.15)
            if column == 0:
                ax.set_ylabel("Product recall@10 (%)")
    axes[0, 0].legend(fontsize=8, ncol=2, frameon=False)
    fig.suptitle("Search cost versus product recall on 3,000 unseen-product queries", fontsize=15)
    fig.text(
        0.5,
        0.005,
        "FAISS CPU IVF-Flat, four threads. Points sweep nprobe=1,4,16,64. "
        "Dotted line: exact-search product recall (65.17%).\n"
        "Both indexes store/search FP32 vectors; legend precision describes centroid training. "
        "These are batch throughput timings.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    save(fig, "search_tradeoffs")


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        ]
    )


def report(data):
    rows = []
    for row in data["crossing_groups"]:
        rows.append(
            [
                row["precision"].upper(),
                "Natural" if row["workload"] == "natural" else "Long-tail",
                f"{row['k']:,}",
                f"{row['epochs']['value']:.1f}",
                f"{row['flash_ms']['value']:.1f}",
                f"{row['emeans_ms']['value']:.1f}",
                f"{row['speedup']['value']:.2f}x",
            ]
        )
    timing_table = table(
        [
            "Precision",
            "Training distribution",
            "Clusters",
            "e-means epochs",
            "Flash@25 ms",
            "e-means ms",
            "Paired speedup",
        ],
        rows,
    )
    paper_table = table(
        ["Distribution", "Clusters", "Median epochs", "Median speedup"],
        [
            [
                "Natural" if r["workload"] == "natural" else "Long-tail",
                f"{r['k']:,}",
                f"{r['epochs']['value']:.1f}",
                f"{r['speedup']['value']:.2f}x",
            ]
            for r in data["paper_precision_pairing"]
        ],
    )
    search_table = table(
        [
            "Precision",
            "Distribution",
            "Clusters",
            "Flash product R@10",
            "e-means product R@10",
            "Paired difference, pp [95% CI]",
        ],
        [
            [
                r["precision"].upper(),
                "Natural" if r["workload"] == "natural" else "Long-tail",
                f"{r['k']:,}",
                f"{100 * r['flash_product_recall_at_10']:.2f}%",
                f"{100 * r['emeans_product_recall_at_10']:.2f}%",
                f"{r['product_recall_at_10_delta_pp']['value']:+.3f} "
                f"[{r['product_recall_at_10_delta_pp']['ci95_seed_bootstrap'][0]:+.3f}, "
                f"{r['product_recall_at_10_delta_pp']['ci95_seed_bootstrap'][1]:+.3f}]",
            ]
            for r in data["search_groups"]
            if r["nprobe"] == 16
        ],
    )
    revival_table = table(
        [
            "Distribution",
            "Clusters",
            "Loss change without revival",
            "Underrepresented-category loss change",
        ],
        [
            [
                "Natural" if r["workload"] == "natural" else "Long-tail",
                f"{r['k']:,}",
                f"{r['no_revival_vs_default_mse_percent']['value']:+.2f}%",
                f"{r['no_revival_vs_default_rare_category_mse_percent']['value']:+.2f}%",
            ]
            for r in data["revival_diagnostic"]
        ],
    )
    example = [
        r for r in data["precision_comparisons"] if r["workload"] == "natural" and r["k"] == 1024
    ]
    precision_table = table(
        ["Method and fixed budget", "Precision", "Median fit ms", "Mean validation MSE"],
        [
            [
                f"{r['algorithm']}@{r['budget']}",
                r["precision"].upper(),
                f"{r['fit_ms']['value']:.2f}",
                f"{r['validation_mse']['value']:.7f}",
            ]
            for r in example
        ],
    )
    search_counts = []
    for probe in [1, 4, 16, 64]:
        rr = [r for r in data["search_pairs"] if r["nprobe"] == probe]
        wins_f = sum(r["product_recall_at_10_delta_pp"] < -1e-10 for r in rr)
        wins_e = sum(r["product_recall_at_10_delta_pp"] > 1e-10 for r in rr)
        search_counts.append([probe, wins_f, wins_e, len(rr) - wins_f - wins_e])
    count_table = table(
        ["Buckets searched", "Flash higher recall", "e-means higher recall", "Ties"], search_counts
    )
    audit = data["audit"]
    text = f"""# E-means versus Flash-KMeans: completed product-image study

21 November 2026. **1,220 fit configurations, 140 IVF indexes, 560 search settings.**
The detached campaign took {audit["elapsed_minutes"]:.1f} minutes (13:02–14:52 IST).

E-means was faster to reach Flash-KMeans's 25-iteration validation loss in all **60/60**
paired precision/workload/cluster/seed cases. The median speedups were **1.58–4.08x in
FP16**, **1.75–4.34x in BF16**, and **7.71–18.37x in IEEE FP32**. Product-search gains
were small and inconsistent, and Flash-KMeans won several low-probe search comparisons.

The practical result is stronger evidence for efficient centroid training than for
improved product-search quality. These are measurements on one fixed dataset and one
laptop, not 60 independent dataset replications.

## What we tested

Stanford Online Products: 120,053 images, frozen ImageNet ResNet-18, L2-normalized
512-dimensional FP32 embeddings. Fit clustering on 53,597 official training images,
validate on 5,954 other training images, and search 57,502 gallery images with 3,000
queries from official test products. Training and test product identities are disjoint.
The embedding model was not fine-tuned for product identity.

The controlled long-tail workload retains 5% of one training supercategory (bicycles),
leaving 50,034 fitting images and 5,558 validation images; the search queries/gallery
remain identical. Cluster counts are 256 and 1,024; optimizer seeds are 10–14. Both
algorithms receive the same initial rows across precisions and budgets.

The official released implementations are FAISS 1.16.0 e-means and Flash-KMeans 0.3.1,
running unmodified on an RTX 3060 Laptop GPU (6 GB) with Triton on Windows. Tensor
representation and accumulator behavior follow each upstream implementation. FP32
uses IEEE dot arithmetic with TF32 disabled; FP16/BF16 e-means retain FP32 centroid
state while Flash stores its centers in the requested representation.

## Clustering: faster at the measured loss target

For each seed, independently train each e-means budget and select the first measured
budget whose validation MSE meets the paired Flash@25 MSE. Every seed crossed within
the tested range: 1.4–5.0 epochs overall. Group medians were 1.8–2.8 epochs. Every
crossing was faster than its matched-precision Flash@25 baseline.

{timing_table}

Times and epochs are medians over five seeds. Speedup is the median of paired ratios,
which need not equal the ratio of the displayed median times. Uploads, compilation,
warmup, embedding extraction and loss scoring are excluded from warm fit timing.
The full wall-clock campaign includes process isolation and evaluation overhead.

![Matched-quality warm training speedups](matched_quality_speedups.png)

At a simple fixed budget of five epochs, e-means had lower validation MSE than Flash@25
in all 60 matched cases. Mean paired improvements across the 12 groups were **0.20–0.79%**.
At three epochs it won 55/60 cases, showing that a universal short epoch budget would
miss some targets. E-means at ten epochs reduced group-mean MSE by **0.34–1.01%**.

E-means visited 5.6–20% as many training rows as Flash@25 at the chosen crossings.
This is an assignment-work proxy, not measured FLOPs, energy or carbon savings.
Time-to-target excludes the cost of searching the budget grid; a user does not get
that exploratory sweep for free.

![Training time and validation loss curves](training_tradeoffs.png)

## Precision: FP32 inflated the relative speedup, with little quality gain

At matched fixed budgets (Flash@25, e-means@5), changes in group-mean validation MSE
between precisions stayed below 0.08% in magnitude. FP32 gave no consistent loss
improvement. Flash@25 in IEEE FP32 was about 4.6–5.9x slower than its FP16 counterpart.
The 16–18x FP32 e-means speedups therefore compare against a much slower FP32 baseline;
they do not mean FP32 e-means beats the best FP16/BF16 configuration by that factor.

Natural workload, 1,024 clusters, fixed budgets:

{precision_table}

For the natural 1,024-cluster target, median e-means crossing times were 44.4 ms in
FP16, 41.8 ms in BF16, and 60.9 ms in FP32. FP16/BF16 are sensible candidates for this
hardware; the small differences do not establish a universal precision winner.
Precision phases ran sequentially, rather than being interleaved, and no thermal or
power telemetry was recorded. Avoid interpreting small timing differences as intrinsic.

E-means did not uniformly use less memory. Across selected pairs, median peak allocated
memory was about 126 MiB for FP16/BF16 e-means versus 103 MiB for Flash, partly because
e-means keeps FP32 source rows resident for per-batch casting. In FP32 those medians
were about 125 MiB versus 206 MiB. These are allocations measured by PyTorch, not total
GPU process memory, and input-residency choices affect the comparison.

## Product search: similar overall, with real Flash-KMeans wins

The learned centroids were injected into FAISS CPU IVF-Flat without retraining. All
indexes store/search the same FP32 gallery vectors using four CPU threads, regardless
of the precision used to train their centroids. Search sweeps nprobe=1,4,16,64; nprobe
is the number of index buckets examined. Equal nprobe does not guarantee equal candidate
counts or query time because bucket sizes differ.

At nprobe=16, average paired product recall@10 differences ranged from **−0.15 to
+0.31 percentage points** across the 12 groups. Eleven of their twelve pointwise 95%
seed-bootstrap intervals include zero. The remaining small positive interval is not
corrected for multiple comparisons and does not establish a universal search advantage.

{search_table}

At nprobe=16, median query-time speedup ratios across groups ranged from 0.95–1.14x.
Warm centroid-training improvements did not translate into comparable query-speed
improvements. Including index population reduced FP16/BF16 fit-plus-build speedups to
roughly 1.09–1.43x; shared embedding extraction took about ten minutes.

The exact FP32 nearest-neighbor reference achieved **65.17% product recall@10** and
**50.27% recall@1** with these embeddings. Exact-neighbor recall@10 is a separate metric:
it asks whether IVF recovered the exact nearest vectors, not whether their product
labels match. Approximate search can sometimes outperform exact search on product
labels, so this reference is not a mathematical upper bound on semantic recall.
Its stored timing includes writing the reference and scoring, and is not an equivalent
warm search benchmark; do not use it to claim an exact-versus-IVF speedup.

![Product search quality versus batch search cost](search_tradeoffs.png)

Observed product-recall wins over the 60 paired configurations at each nprobe:

{count_table}

These counts reuse the same fixed queries and related fits. They are descriptive,
not independent statistical trials. The 48 search groups and their intervals are
exploratory comparisons; none was selected as a preregistered primary nprobe.

**Concrete counterexample:** on the natural workload with 1,024 clusters and FP16,
at nprobe=1, mean product recall@10 was **35.87% for Flash versus 34.81% for e-means**.
Flash won all five seeds; the mean paired e-means difference was −1.06 percentage
points (pointwise 95% seed-bootstrap interval −1.50 to −0.53). The long-tail FP16
workload similarly favored Flash by 0.87 points at nprobe=1 in all five seeds.
At nprobe=4 on that long-tail workload, Flash won all five seeds by 0.51 points on
average. At nprobe=16 the differences became much smaller.

![Search differences: negative values favor Flash-KMeans](product_search_differences.png)

Flash also completed the same number of low-precision passes faster in every paired
FP16/BF16 comparison at 1,2,3,5,10 passes (200/200 configurations). E-means's advantage
was reaching a better loss with fewer passes. Equal passes do not imply equal solution
quality, so these same-pass results complement the matched-quality comparison.

## Rare groups and revival

Rare-product recall uses the 1,505 query products with at most three matching gallery
images. The underrepresented bicycle category has 157 queries. At nprobe=16, group-mean
rare-product differences were small (−0.11 to +0.57 points); bicycle-category differences
ranged from −0.51 to +1.02 points. This study did not reproduce the earlier synthetic
rare-cluster-collapse failure. A downsampled semantic category is not necessarily an
isolated mode in embedding space, so its absence does not refute that mechanism.

Disabling revival worsened validation MSE in **20/20** BF16 five-epoch paired fits,
including the underrepresented category's loss on the original validation distribution:

{revival_table}

These are matched-budget clustering ablations. The no-revival search indexes were
evaluated at five epochs, while default e-means search indexes use their selected
crossing budgets. Those query results cannot isolate the causal effect of revival
without an additional search evaluation of default e-means at the same five epochs.

## How this relates to the paper and Version 1

The [paper](https://arxiv.org/abs/2611.09501) reports reaching Lloyd@25 loss in 1.4–2.6
epochs, with 10–45x GPU speedups in its embedding benchmarks. Its official timing route
uses BF16 e-means against FP16 Flash-KMeans. Our same pairing gave:

{paper_table}

This supports the fewer-pass training result on a new application. It does not reproduce
the 10–45x factor in the paper's primary precision pairing on this laptop. The authors'
[reproduction instructions](https://github.com/facebookresearch/faiss/tree/main/benchs/e_means)
use much larger data on H100 GPUs with CuTe kernels; we use approximately 50,000 fitting
images on an RTX 3060 with Triton. Lower speedups here are a workload/hardware transfer
result, not a direct contradiction of measurements on the paper's own configurations.
The FP32 control's large ratios should not be presented as reproduction of that claim.

Version 1 compared against a local shared-primitive Lloyd GPU reference and included
synthetic cases plus image curation. This version measures the official Flash-KMeans
implementation and product search. The baselines and downstream tasks differ; retain
both reports instead of combining their numbers into a single universal winner.

## Integrity, uncertainty and artifacts

The independent audit verified all **1,220 centroid hashes**, all 18 snapshotted source
hashes, feature/split/receipt hashes, full planned fit inventory, every selected search
index and shared initialization across algorithms and precisions. Recomputing the
target crossings agreed with the controller summary. No measurements were changed.

A Windows file-lock error stopped the progress-heartbeat thread. The main controller
continued and completed all fits, indexes and summaries. This affected progress updates,
not the verified measurements. At nprobe=1 some lists contain fewer than ten candidates;
FAISS pads them with −1 and the scorer masks these entries correctly.

Confidence intervals enumerate all 3,125 bootstrap resamples of the five optimizer
seeds. They describe seed variability on this fixed dataset/split/hardware, not
uncertainty across new datasets or production environments. Query-level predictions
were not stored, so paired per-query significance tests cannot be reconstructed from
the aggregate results alone. Results concern a frozen ImageNet encoder, Euclidean
clustering and CPU IVF-Flat retrieval; they do not establish classifier-training gains.

- [Complete derived analysis](analysis.json)
- [Independent audit](audit.json)
- [All paired time-to-target measurements](paired_crossings.csv)
- [All paired search measurements](paired_search.csv)
- [Frozen run plan and source provenance](../results/comparison/run_manifest.json)
- [Raw fit CSV](../results/comparison/fits.csv)
- [Raw fit JSON](../results/comparison/fits/)
- [Raw search JSON](../results/comparison/retrieval/)
- [Original protocol](../PROTOCOL.md)

Reproduce this analysis using the existing project-local uv environment (no installation):

```powershell
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONPYCACHEPREFIX = 'E:\\E-means\\experiments\\v2_flash\\.cache\\pycache'
.\\.venv\\Scripts\\python.exe experiments\\v2_flash\\analysis\\analyze_results.py
.\\.venv\\Scripts\\python.exe experiments\\v2_flash\\analysis\\render_report.py
```
"""
    (HERE / "REPORT.md").write_text(text, encoding="utf-8")


def main():
    data = json.loads((HERE / "analysis.json").read_text(encoding="utf-8"))
    figures(data)
    report(data)
    print("Created REPORT.md and four scientific figures in PNG and SVG.")


if __name__ == "__main__":
    main()

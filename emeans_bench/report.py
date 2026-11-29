"""Paired bootstrap summaries, validation-target comparisons and shareable figures."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def bootstrap_median(values: list[float]) -> dict:
    x = np.asarray(values, dtype=float)
    if not len(x):
        return {"median": None, "ci_low": None, "ci_high": None, "n": 0}
    rng = np.random.default_rng(271828)
    boot = np.median(x[rng.integers(0, len(x), size=(10000, len(x)))], axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"median": float(np.median(x)), "ci_low": float(lo), "ci_high": float(hi), "n": len(x)}


def paired_summary(rows: list[dict], left: tuple[str, int], right: tuple[str, int]) -> list[dict]:
    groups = defaultdict(dict)
    for r in rows:
        if (r["algorithm"], r["budget"]) in [left, right]:
            groups[(r["dataset"], r["initialization"], r["seed"])][
                (r["algorithm"], r["budget"])
            ] = r
    cases = defaultdict(list)
    for (dataset, init, seed), pair in groups.items():
        if left in pair and right in pair:
            a, b = pair[left], pair[right]
            if a["initial_centroids_sha256"] != b["initial_centroids_sha256"]:
                raise ValueError("Paired runs used different starting centroids")
            cases[(dataset, init)].append(
                {
                    "seed": seed,
                    "test_mse_ratio": a["test_mse"] / b["test_mse"],
                    "speedup": b["fit_seconds"] / a["fit_seconds"],
                    "cpu_speedup": b["cpu_seconds"] / a["cpu_seconds"]
                    if a["cpu_seconds"] > 0 and b["cpu_seconds"] > 0
                    else None,
                    "initialization_plus_fit_speedup": b["initialization_plus_fit_seconds"]
                    / a["initialization_plus_fit_seconds"],
                    "ari_delta": a["ari"] - b["ari"],
                    "macro_f1_delta": a["macro_f1_train_majority_mapping"]
                    - b["macro_f1_train_majority_mapping"],
                    "rare_recall_delta": a["rare_recall"] - b["rare_recall"]
                    if a["rare_recall"] is not None
                    else None,
                    "pareto_win": a["test_mse"] <= b["test_mse"] * 1.01
                    and a["fit_seconds"] < b["fit_seconds"],
                }
            )
    result = []
    for (dataset, init), pairs in sorted(cases.items()):
        summary = {
            "dataset": dataset,
            "initialization": init,
            "n_pairs": len(pairs),
            "left": list(left),
            "right": list(right),
            "fraction_faster_and_within_1pct_loss": float(
                np.mean([p["pareto_win"] for p in pairs])
            ),
        }
        for key in [
            "test_mse_ratio",
            "speedup",
            "cpu_speedup",
            "initialization_plus_fit_speedup",
            "ari_delta",
            "macro_f1_delta",
            "rare_recall_delta",
        ]:
            summary[key] = bootstrap_median([p[key] for p in pairs if p[key] is not None])
        ratio, speed = summary["test_mse_ratio"], summary["speedup"]
        if ratio["ci_low"] > 1.01:
            verdict = "k-means lower loss"
        elif speed["ci_high"] < 1 and ratio["ci_low"] >= 0.99:
            verdict = "k-means faster at comparable or lower loss"
        elif speed["ci_low"] > 1 and ratio["ci_high"] <= 1.01:
            verdict = "e-means faster at comparable or lower loss"
        else:
            verdict = "mixed or inconclusive"
        summary["verdict"] = verdict
        result.append(summary)
    return result


def validation_target_summary(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["initialization"], r["seed"])].append(r)
    result = []
    for (dataset, init, seed), records in sorted(groups.items()):
        baseline = next(
            (r for r in records if r["algorithm"] == "lloyd" and r["budget"] == 25), None
        )
        if baseline is None:
            continue
        target = baseline["validation_mse"] * 1.01
        acceptable = [
            r for r in records if r["algorithm"] == "emeans" and r["validation_mse"] <= target
        ]
        selected = min(acceptable, key=lambda r: r["fit_seconds"]) if acceptable else None
        result.append(
            {
                "dataset": dataset,
                "initialization": init,
                "seed": seed,
                "validation_target_mse": target,
                "reached": selected is not None,
                "selected_epochs": selected["budget"] if selected else None,
                "selected_fit_seconds": selected["fit_seconds"] if selected else None,
                "speedup_vs_lloyd25": baseline["fit_seconds"] / selected["fit_seconds"]
                if selected
                else None,
                "selected_test_mse_ratio": selected["test_mse"] / baseline["test_mse"]
                if selected
                else None,
            }
        )
    return result


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()}
            )


def _figures(rows: list[dict], primary: list[dict], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    plots = output / "plots"
    plots.mkdir(exist_ok=True)
    device = rows[0].get("device", "cpu").upper()
    cases = sorted(
        {(r["dataset"], r["initialization"]) for r in rows if r["initialization"] != "oracle"}
    )
    for init in sorted({i for _, i in cases}):
        names = [d for d, i in cases if i == init]
        fig, axes = plt.subplots(
            (len(names) + 2) // 3, 3, figsize=(15, 3.7 * ((len(names) + 2) // 3)), squeeze=False
        )
        for ax, name in zip(axes.ravel(), names, strict=False):
            for algorithm, color, marker in [("lloyd", "#c45a23", "s"), ("emeans", "#147d92", "o")]:
                data = [
                    r
                    for r in rows
                    if r["dataset"] == name
                    and r["initialization"] == init
                    and r["algorithm"] == algorithm
                ]
                budgets = sorted({r["budget"] for r in data})
                times, losses = [], []
                for budget in budgets:
                    group = [r for r in data if r["budget"] == budget]
                    times.append(np.median([r["fit_seconds"] for r in group]))
                    losses.append(np.median([r["test_mse"] for r in group]))
                ax.plot(times, losses, color=color, marker=marker, label=algorithm)
                for x, y, b in zip(times, losses, budgets, strict=True):
                    ax.annotate(
                        str(b), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8
                    )
            ax.set(
                xscale="log", xlabel="Training seconds (median)", ylabel="Held-out MSE", title=name
            )
            ax.legend()
            ax.grid(alpha=0.15)
        for ax in axes.ravel()[len(names) :]:
            ax.set_visible(False)
        fig.suptitle(
            f"{device} loss versus training time | initialization: {init}\n"
            "Numbers are independent fit budgets, not checkpoints along one trajectory"
        )
        fig.tight_layout()
        fig.savefig(plots / f"loss_time_{init.replace('+', 'p')}.png", dpi=170)
        plt.close(fig)
    if primary:
        chosen = [p for p in primary if p["initialization"] == "kmeans++"]
        if not chosen:
            chosen = primary
        fig, ax = plt.subplots(figsize=(10, max(3, len(chosen) * 0.55)))
        for index, p in enumerate(chosen):
            m = p["test_mse_ratio"]
            ax.errorbar(
                m["median"],
                index,
                xerr=[[m["median"] - m["ci_low"]], [m["ci_high"] - m["median"]]],
                fmt="o",
                color="#147d92",
                capsize=3,
            )
        ax.axvline(1, color="#c45a23", linestyle="--")
        ax.set(
            yticks=range(len(chosen)),
            yticklabels=[p["dataset"] for p in chosen],
            xlabel="Test MSE ratio: e-means (5 epochs) / Lloyd (25 iterations)",
            title="Paired medians and pointwise 95% bootstrap intervals",
        )
        ax.grid(axis="x", alpha=0.15)
        fig.tight_layout()
        fig.savefig(plots / "quality_ratios.png", dpi=170)
        plt.close(fig)


def generate_report(output: Path) -> dict:
    rows = [
        json.loads(line)
        for line in (output / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if not rows:
        raise ValueError("No completed benchmark fits")
    primary = paired_summary(rows, ("emeans", 5), ("lloyd", 25))
    equal = paired_summary(rows, ("emeans", 5), ("lloyd", 5))
    ablation = paired_summary(rows, ("emeans_no_revival", 5), ("emeans", 5))
    count_revival = paired_summary(rows, ("emeans_count_revival", 5), ("emeans", 5))
    targets = validation_target_summary(rows)
    summary = {
        "fits": len(rows),
        "primary_5_vs_25": primary,
        "equal_passes_5_vs_5": equal,
        "no_revival_vs_defaults": ablation,
        "explicit_count_revival_vs_defaults": count_revival,
        "validation_target_runs": targets,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(output / "runs.csv", rows)
    _write_csv(output / "validation_targets.csv", targets)
    device = rows[0].get("device", "cpu").upper()
    gpu_backend = rows[0].get("recipe", {}).get("assignment_backend", "native")
    implementation = (
        "Official FAISS 1.16.0 NumPy e-means and FAISS Lloyd"
        if device == "CPU"
        else f"Official FAISS {gpu_backend} float32 e-means and a full-batch Lloyd reference "
        "sharing its exact upstream assignment primitive; GPU timing is CUDA synchronized. "
        "This baseline is not Flash-KMeans and does not reproduce the paper's GPU comparison"
    )
    lines = [
        f"# E-means versus k-means: measured {device} results",
        "",
        f"{len(rows)} completed fits. {implementation}; "
        "shared float32 starting centroids and fixed threads. See config.json, environment.json, "
        "datasets.json and runs.jsonl for the complete evidence.",
        "",
        "## Five e-means epochs versus 25 Lloyd iterations",
        "",
        "Loss ratios below 1 favor e-means; speedups above 1 favor e-means. Brackets are "
        "pointwise 95% paired bootstrap intervals over optimization seeds. The 1% loss "
        "tolerance was fixed before the experiment. These intervals describe optimization "
        "variability on fixed datasets; they are not population confidence or family-wise tests.",
        "",
        "| Dataset | Initialization | Pairs | Test MSE ratio [95% CI] | "
        "Training speedup [95% CI] | Finding |",
        "|---|---|---:|---:|---:|---|",
    ]
    for p in primary:
        r, t = p["test_mse_ratio"], p["speedup"]
        lines.append(
            f"| {p['dataset']} | {p['initialization']} | {p['n_pairs']} | "
            f"{r['median']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] | "
            f"{t['median']:.2f}x [{t['ci_low']:.2f}, {t['ci_high']:.2f}] | {p['verdict']} |"
        )
    lines += [
        "",
        "## Equal computation: five passes each",
        "",
        "| Dataset | Initialization | Test MSE ratio [95% CI] | Training speedup |",
        "|---|---|---:|---:|",
    ]
    for p in equal:
        r = p["test_mse_ratio"]
        lines.append(
            f"| {p['dataset']} | {p['initialization']} | {r['median']:.3f} "
            f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] | {p['speedup']['median']:.2f}x |"
        )
    lines += [
        "",
        "## Validation-target comparison",
        "",
        "For each seed, the target is Lloyd-25 validation MSE plus 1%. Among independent "
        "e-means fits at 1, 2, 3 and 5 epochs that meet it, select the lowest measured "
        "training time. Unreached targets remain unreached. This grid estimate excludes "
        "the cost of trying the other configurations and is not a continuous time-to-target "
        "measurement. Test loss is evaluated only after selection.",
        "",
        "| Dataset | Initialization | Reached / total | Median speedup among reached |",
        "|---|---|---:|---:|",
    ]
    groups = defaultdict(list)
    for target in targets:
        groups[(target["dataset"], target["initialization"])].append(target)
    for (name, init), records in sorted(groups.items()):
        reached = [r for r in records if r["reached"]]
        speed = (
            f"{np.median([r['speedup_vs_lloyd25'] for r in reached]):.2f}x" if reached else "n/a"
        )
        lines.append(f"| {name} | {init} | {len(reached)} / {len(records)} | {speed} |")
    lines += [
        "",
        "## Rare-group diagnostics and revival ablation",
        "",
        "Class predictions use a cluster-to-majority-class map learned on training data. "
        "The ablation disables revival while keeping the same data, starts, seeds and "
        "epoch budget. Oracle initialization is a controlled synthetic mechanism test.",
        "",
        "| Dataset | Initialization | Algorithm | Median rare recall | "
        "Median rare MSE | Median splits |",
        "|---|---|---|---:|---:|---:|",
    ]
    rare_groups = defaultdict(list)
    for r in rows:
        if r["rare_recall"] is not None and (
            (r["algorithm"] == "lloyd" and r["budget"] == 25)
            or (r["algorithm"] in ["emeans", "emeans_no_revival"] and r["budget"] == 5)
        ):
            rare_groups[(r["dataset"], r["initialization"], r["algorithm"])].append(r)
    for (name, init, algo), group in sorted(rare_groups.items()):
        lines.append(
            f"| {name} | {init} | {algo} | "
            f"{np.median([r['rare_recall'] for r in group]):.3f} | "
            f"{np.median([r['rare_mse'] for r in group]):.3f} | "
            f"{np.median([r['n_splits'] for r in group]):.0f} |"
        )
    if count_revival:
        lines += [
            "",
            "## Low-dimensional default versus explicit count revival",
            "",
            "FAISS 1.16.0 disables revival by default at d <= 2. The following ratios "
            "compare explicit unused_threshold=0.1 with that installed default, at five "
            "epochs from identical starts. This is a parameter ablation, not an exact "
            "reimplementation of the older paper recipe.",
            "",
            "| Dataset | Initialization | Explicit/default test MSE ratio [95% CI] |",
            "|---|---|---:|",
        ]
        for p in count_revival:
            r = p["test_mse_ratio"]
            lines.append(
                f"| {p['dataset']} | {p['initialization']} | {r['median']:.3f} "
                f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] |"
            )
    lines += [
        "",
        "## Limits",
        "",
        f"These are laptop {device} measurements on modest fixed datasets, not a reproduction "
        "of the paper's large GPU workloads. Data loading, embedding extraction, "
        "initialization and evaluation are excluded from training time and recorded "
        "separately where applicable. Common initialization is charged to both methods "
        "in the raw initialization_plus_fit_seconds field. CPU seconds and assignment "
        "counts are work proxies, not energy measurements. RSS is sampled in a shared "
        "process and cannot support isolated peak-memory claims. Timings below a few "
        "milliseconds are noisy. Only optimization seeds vary; the data draws are fixed. "
        "Synthetic stress cases test specific mechanisms and do not estimate real-world "
        "failure rates. No GPU speedup is inferred from CPU results.",
        "",
        "## Research sources",
        "",
        "- [Original e-means preprint](https://arxiv.org/abs/2611.09501)",
        "- [Official FAISS implementation](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)",
        "- [Authors' reproduction instructions](https://github.com/facebookresearch/faiss/tree/main/benchs/e_means)",
        "- [Small Is Not Dead](https://arxiv.org/abs/2611.18238)",
        "- [Two Counterexamples for e-means](https://arxiv.org/abs/2611.22065)",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    _figures(rows, primary, output)
    return summary

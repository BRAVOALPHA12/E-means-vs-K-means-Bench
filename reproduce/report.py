"""Summarize only this run; never update posts, root documentation or bundles."""

# ruff: noqa: E501 -- generated Markdown prose and table headers.

from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np
from common import EXPERIMENT, OUT, read, sha, write
from search import pair_name


def build():
    if EXPERIMENT != "v2_1":
        return legacy_report()
    selected = read(OUT / "selection.json")
    held = read(OUT / "clustering_test.json")
    if held["selection_sha256"] != sha(OUT / "selection.json"):
        raise ValueError("Selection changed after final clustering-test scoring")
    groups, rows, retrieval = defaultdict(list), [], []
    for pair in held["pairs"]:
        search = read(OUT / "retrieval" / (pair_name(pair) + ".json"))
        if search["status"] != "complete":
            raise ValueError("Incomplete retrieval pair")
        groups[(pair["dataset"], pair["encoder"], pair["precision"], pair["k"])].append(pair)
        rows.append(
            {
                key: pair[key]
                for key in [
                    "dataset",
                    "encoder",
                    "precision",
                    "k",
                    "seed",
                    "emeans_epochs",
                    "crossed_validation_target",
                    "speedup_at_validation_target",
                    "test_mse_ratio",
                ]
            }
        )
        for fraction, values in search["candidate_budgets"].items():
            retrieval.append(
                {
                    "pair": pair_name(pair),
                    "mode": "candidate_budget",
                    "budget": fraction,
                    "flash_recall10": values["flash"]["metrics"]["target_recall_at_10"],
                    "emeans_recall10": values["emeans"]["metrics"]["target_recall_at_10"],
                    "both_deadlines_met": None,
                }
            )
        for limit, values in search["latency_ceilings"].items():
            retrieval.append(
                {
                    "pair": pair_name(pair),
                    "mode": "latency_ceiling_ms",
                    "budget": limit,
                    "flash_recall10": values["flash"].get("metrics", {}).get("target_recall_at_10"),
                    "emeans_recall10": values["emeans"]
                    .get("metrics", {})
                    .get("target_recall_at_10"),
                    "both_deadlines_met": values["both_test_deadlines_met"],
                }
            )
    write(
        OUT / "summary.json",
        {
            "status": "complete",
            "selection_pairs": len(selected["pairs"]),
            "training": rows,
            "retrieval": retrieval,
            "latency_comparison_rule": "Compare quality only if both held-out p95 deadlines were met; retain all failures.",
            "independent_dataset_replications": 2,
        },
    )
    for name, values in [("training.csv", rows), ("retrieval.csv", retrieval)]:
        with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    lines = [
        "# V2.1 results",
        "",
        "These measurements extend V1 and V2. They do not replace earlier results.",
        "",
        "GPU clustering timings exclude feature extraction, upload, scoring and CPU index construction. Each fit records those costs separately where measured. Search runs on CPU, using the same gallery for both algorithms.",
        "",
        "| Dataset | Encoder | Precision | k | Target reached | Median target speedup | Test MSE E / Flash |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for key, values in sorted(groups.items()):
        speeds = [
            v["speedup_at_validation_target"] for v in values if v["crossed_validation_target"]
        ]
        speed = f"{np.median(speeds):.3f}x" if speeds else "not reached"
        loss = np.median([v["test_mse_ratio"] for v in values])
        lines.append(
            "| "
            + " | ".join(map(str, key))
            + f" | {len(speeds)}/{len(values)} | {speed} | {loss:.5f} |"
        )
    lines += [
        "",
        "MSE ratios below one favor e-means; speedups above one favor e-means. Speedups summarize only crossed pairs; target failures remain in the counts. Five seeds measure initialization sensitivity on these datasets, not population-wide certainty.",
        "",
        "## Matched search budgets",
        "",
        "| Dataset / encoder / precision / k | Mode | Budget | Eligible pairs | Median R@10 difference (E − Flash), percentage points |",
        "|---|---|---:|---:|---:|",
    ]
    search_groups = defaultdict(list)
    for pair in held["pairs"]:
        for row in retrieval:
            if row["pair"] == pair_name(pair):
                key = (
                    pair["dataset"],
                    pair["encoder"],
                    pair["precision"],
                    pair["k"],
                    row["mode"],
                    row["budget"],
                )
                search_groups[key].append(row)
    for key, values in sorted(search_groups.items()):
        eligible = [v for v in values if v["mode"] == "candidate_budget" or v["both_deadlines_met"]]
        differences = [100 * (v["emeans_recall10"] - v["flash_recall10"]) for v in eligible]
        difference = f"{np.median(differences):+.3f}" if differences else "not feasible"
        cell = " / ".join(map(str, key[:4]))
        lines.append(
            f"| {cell} | {key[4]} | {key[5]} | {len(eligible)}/{len(values)} | {difference} |"
        )
    lines += [
        "",
        "Candidate budgets count actual gallery distances and exclude coarse centroid comparisons; they are not equal wall-clock budgets. All index-build times, calibration profiles, selected nprobe, held-out p50/p95/p99, batch throughput and deadline failures remain in per-pair retrieval JSON and prediction NPZ files.",
        "",
        "## Interpretation limits",
        "",
        "SOP measures unseen product identities; Flowers102 measures known flower categories with different images. Flowers is smaller and uses different k, so this is a domain-and-scale extension. The encoder factor combines architecture, pretraining and official preprocessing. No audit of pretraining-image overlap was performed. Compare raw MSE only within each dataset/encoder space. No new long-tail intervention is included in this crossed extension.",
        "",
        "V1, V2, the existing-index budget study and all publication drafts are preserved. See the local protocol for sources and split definitions.",
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def legacy_report():
    """Reproduction output remains separate from the published measurements."""
    selection = read(OUT / "selection.json")
    records = [read(OUT / "retrieval" / (pair_name(pair) + ".json")) for pair in selection["pairs"]]
    write(
        OUT / "summary.json",
        {
            "experiment": EXPERIMENT,
            "status": "complete",
            "selection": selection,
            "retrieval": records,
        },
    )
    lines = [
        f"# Independent {EXPERIMENT} reproduction",
        "",
        "Fresh fits and search; no earlier experiment run is required. Original published results remain separate.",
        "",
        "| Dataset / precision / k / seed | Target reached | Warm-fit target speedup |",
        "|---|---|---:|",
    ]
    for pair in selection["pairs"]:
        speed = pair["speedup_at_validation_target"]
        label = "/".join(str(pair[k]) for k in ["dataset", "precision", "k", "seed"])
        lines.append(
            f"| {label} | {pair['crossed_validation_target']} | {speed:.3f}x |"
            if speed is not None
            else f"| {label} | False | target not reached |"
        )
    if EXPERIMENT == "budget":
        lines += [
            "",
            "This rebuilds the published validation-selected epoch budgets from bundled protocol specifications, rather than using earlier saved centroids or rerunning budget selection. Current validation attainment is checked again. Candidate caps and held-out latency choices are measured anew; inspect summary.json for all failures.",
        ]
    else:
        lines += [
            "",
            "Fixed nprobe search and the BF16 no-revival control are saved in per-pair retrieval JSON/NPZ. Original V2 uses validation-loss selection and product-query evaluation; it has no additional independent clustering-test partition.",
        ]
    lines += [
        "",
        "See summary.json, selection.json, fits/, centroids/, retrieval/ and run_manifest.json for complete measurements and provenance.",
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

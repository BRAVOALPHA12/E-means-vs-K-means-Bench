"""Render trace-backed explanations and measured results into GIF/MP4 share assets."""
# ruff: noqa: E402
# Project package lookup and local cache paths must be set before optional imports.

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")

import faiss
import imageio_ffmpeg
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image
from threadpoolctl import threadpool_limits

from emeans_bench.environment import local_caches, sha256

BG, WHITE, MUTED = "#F7F6F2", "#29343D", "#657174"
TEAL, ORANGE, PINK = "#A9D3C0", "#EBC3AC", "#DFB3CD"
TEAL_INK = "#356657"
PALETTE = np.array([TEAL, "#BED2E5", "#D4C8E8", "#EBDDAF", ORANGE])
ASSETS = ROOT / "docs" / "assets" / "animations"
MEDIA = ROOT / "publishing" / "media"
TEMP = ROOT / ".cache" / "animation-render"
SIZE, FPS = 1080, 24


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_status(phase: str, state: str = "running", **kwargs) -> None:
    value = {"status": state, "phase": phase, "worker_pid": os.getpid(), **kwargs}
    (ROOT / "results" / "animation-status.json").write_text(
        json.dumps(value, indent=2), encoding="utf-8"
    )
    print(json.dumps(value), flush=True)


def nearest(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return faiss.knn(np.ascontiguousarray(x), np.ascontiguousarray(centers), 1)[1].ravel()


def recorded_trace(
    x: np.ndarray, initial: np.ndarray, epochs: int, threshold: float | None = None
) -> dict:
    """Use the official caller-driven lifecycle; verify against official train()."""
    from faiss.contrib.e_means import NumpyEmeans
    from faiss.contrib.e_means.base import _epoch_seed

    kwargs = {"unused_threshold": threshold} if threshold is not None else {}
    model = NumpyEmeans(
        x.shape[1], len(initial), nepochs=epochs, seed=0, capture_assignments=False, **kwargs
    )
    model.begin(len(x), initial)
    centers, passes, splits, batches = [initial.copy()], [0.0], [0], [np.array([], dtype=int)]
    processed = 0
    for epoch, rows in enumerate(model.recipe["epoch_rows"]):
        order = np.random.RandomState(_epoch_seed(0, epoch)).permutation(len(x))
        for begin in range(0, rows, model.recipe["batch_size"]):
            batch = order[begin : min(begin + model.recipe["batch_size"], rows)]
            model.update(model.accumulate(x[batch]))
            processed += len(batch)
            centers.append(model.current_centroids().copy())
            passes.append(processed / len(x))
            splits.append(model.n_splits)
            batches.append(batch)
        model.end_epoch()
    model.finalize()
    centers.append(model.centroids.copy())
    passes.append(passes[-1])
    splits.append(model.n_splits)
    batches.append(np.array([], dtype=int))
    reference = NumpyEmeans(
        x.shape[1], len(initial), nepochs=epochs, seed=0, capture_assignments=False, **kwargs
    )
    reference.train(x, init_centroids=initial)
    error = float(np.max(np.abs(model.centroids - reference.centroids)))
    np.testing.assert_allclose(model.centroids, reference.centroids, rtol=1e-5, atol=1e-5)
    assert model.n_splits == reference.n_splits
    return {
        "centers": np.asarray(centers),
        "passes": np.asarray(passes),
        "splits": np.asarray(splits),
        "batches": batches,
        "recipe": model.recipe,
        "verified_max_absolute_error": error,
    }


def trace_index(trace: dict, data_passes: float) -> int:
    return max(0, int(np.searchsorted(trace["passes"], data_passes, side="right")) - 1)


def save_trace(name: str, trace: dict) -> None:
    np.savez_compressed(
        ASSETS / f"{name}_trace.npz",
        centers=trace["centers"],
        passes=trace["passes"],
        splits=trace["splits"],
    )


def canvas(title: str, subtitle: str, chapter: int):
    fig = plt.figure(figsize=(9, 9), dpi=120, facecolor=BG)
    FigureCanvasAgg(fig)
    fig.text(
        0.065,
        0.945,
        f"E-MEANS / K-MEANS   ·   {chapter:02d} / 04",
        color=TEAL_INK,
        fontsize=10.5,
        weight="bold",
    )
    fig.text(0.065, 0.885, title, color=WHITE, fontsize=25, weight="bold")
    fig.text(0.065, 0.833, subtitle, color=MUTED, fontsize=12)
    return fig


def point_axes(fig, left: float, title: str, bounds: tuple):
    ax = fig.add_axes([left, 0.43, 0.40, 0.34], facecolor="#FFFFFF")
    ax.set(xlim=bounds[:2], ylim=bounds[2:], xticks=[], yticks=[])
    ax.set_title(title, color=WHITE, fontsize=15, pad=14, weight="bold")
    for spine in ax.spines.values():
        spine.set_color("#DDE2DB")
    return ax


def progress_bar(fig):
    ax = fig.add_axes([0.065, 0.385, 0.87, 0.012], facecolor="#EAEDE7")
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = ax.barh([0.5], [0], height=1, color=TEAL)[0]
    text = fig.text(0.5, 0.355, "", ha="center", color=MUTED, fontsize=11)
    return bar, text


def clamp(value: float) -> float:
    return float(np.clip(value, 0, 1))


def setup_update_rules():
    rng = np.random.default_rng(30)
    means = np.array([[-4, -2], [-3, 3], [0, -2], [3, 3], [5, -1]], dtype=np.float32)
    x = np.ascontiguousarray(
        np.repeat(means, 400, axis=0) + rng.normal(0, 0.65, (2000, 2)), dtype=np.float32
    )
    initial = np.ascontiguousarray(
        means + np.array([[-1, 1], [1, 2], [-2, -1], [1, -2], [2, 1]], dtype=np.float32)
    )
    trace = recorded_trace(x, initial, 3)
    save_trace("01_update_rules", trace)
    lloyd = faiss.Kmeans(
        2, 5, niter=1, nredo=1, max_points_per_centroid=len(x), min_points_per_centroid=1, seed=0
    )
    lloyd.train(x, init_centroids=initial)
    fig = canvas(
        "One pass. Two update rules.",
        "2,000 points · identical starting centers · equal rows read",
        1,
    )
    axes = [
        point_axes(fig, left, label, (-7, 9, -5, 7))
        for left, label in [(0.065, "Lloyd: full-batch means"), (0.535, "e-means: mini-batch EMA")]
    ]
    points, stars, trails = [], [], []
    for ax, color in zip(axes, [ORANGE, TEAL], strict=True):
        points.append(ax.scatter(x[:, 0], x[:, 1], s=7, alpha=0.5, linewidths=0))
        stars.append(
            ax.scatter(
                initial[:, 0],
                initial[:, 1],
                marker="*",
                s=220,
                c=color,
                edgecolors=WHITE,
                linewidths=0.8,
                zorder=6,
            )
        )
        trails.append([ax.plot([], [], color=color, alpha=0.65, linewidth=1.5)[0] for _ in initial])
    batch_points = axes[1].scatter(
        [], [], s=35, facecolors="none", edgecolors=WHITE, linewidths=0.9, zorder=5
    )
    bar, counter = progress_bar(fig)
    headline = fig.text(0.065, 0.285, "", color=WHITE, fontsize=19, weight="bold")
    detail = fig.text(0.065, 0.205, "", color=MUTED, fontsize=13, linespacing=1.6)
    fig.text(
        0.065,
        0.085,
        "Point colors = nearest centroid. Stars = centers. Rings = current mini-batch.\n"
        "Pass 1 of 3: watch when each method moves its centers.",
        color=MUTED,
        fontsize=10.5,
        linespacing=1.5,
    )

    def draw(t):
        p = clamp((t - 1) / 8.5)
        index = trace_index(trace, p)
        c_e = trace["centers"][index]
        c_l = lloyd.centroids if p >= 1 else initial
        for i, centers in enumerate([c_l, c_e]):
            stars[i].set_offsets(centers)
            points[i].set_color(PALETTE[nearest(x, centers)])
            for j, line in enumerate(trails[i]):
                history = (
                    np.stack([initial[j], centers[j]])
                    if i == 0
                    else trace["centers"][: index + 1, j]
                )
                line.set_data(history[:, 0], history[:, 1])
        batch = trace["batches"][index]
        batch_points.set_offsets(x[batch] if len(batch) and p < 1 else np.empty((0, 2)))
        bar.set_width(p)
        counter.set_text(f"Data read: {round(p * len(x)):,} / {len(x):,} rows each")
        if p < 1:
            headline.set_text("Lloyd waits for a full pass; e-means updates inside it.")
            detail.set_text(f"Lloyd centroid updates: 0\ne-means mini-batch updates: {index}")
        else:
            headline.set_text("Same rows read. A different update schedule.")
            detail.set_text(f"Lloyd centroid updates: 1\ne-means mini-batch updates: {index}")
        return fig

    return {
        "draw": draw,
        "fig": fig,
        "duration": 12,
        "provenance": {
            "kind": "illustrative dataset, official algorithm states",
            "rows": len(x),
            "dimension": 2,
            "k": 5,
            "trace_verified_max_error": trace["verified_max_absolute_error"],
            "recipe": trace["recipe"],
        },
        "captions": [
            (0, 3, "Both methods start from the same centers on 2,000 points in two dimensions."),
            (3, 7, "Lloyd computes means after reading all rows. e-means updates on mini-batches."),
            (
                7,
                12,
                "Same rows read, different update schedules: watch when the centers move.",
            ),
        ],
    }


def setup_rare_revival():
    from emeans_bench.datasets import synthetic_datasets

    data = next(d for d in synthetic_datasets() if d.name == "rare_isolated_8d")
    initial_path = ROOT / "results/cpu-general/initial_centroids/rare_isolated_8d_kmeans++_0.npy"
    initial = np.load(initial_path, allow_pickle=False)
    default = recorded_trace(data.train, initial, 5)
    disabled = recorded_trace(data.train, initial, 5, threshold=0)
    for name, trace in [("02_rare_default", default), ("02_rare_disabled", disabled)]:
        save_trace(name, trace)
    revival_index = int(np.flatnonzero(default["splits"] > 0)[0])
    revival_pass = default["passes"][revival_index]
    rare_mean = data.train[data.y_train == 7].mean(axis=0)
    center = data.train.mean(axis=0)
    direction = rare_mean - center
    direction /= np.linalg.norm(direction)
    pc = np.linalg.svd((data.train - center).T @ (data.train - center))[0][:, 0]
    pc -= np.dot(pc, direction) * direction
    pc /= np.linalg.norm(pc)
    projection = np.stack([direction, pc], axis=1)
    projected = (data.train - center) @ projection
    display_ids = np.concatenate([np.flatnonzero(data.y_train == label)[::7] for label in range(8)])
    shown = projected[display_ids]
    labels = data.y_train[display_ids]
    lo, hi = projected.min(axis=0) - 2, projected.max(axis=0) + 2
    bounds = (lo[0], hi[0], lo[1], hi[1])
    fig = canvas(
        "Small does not always mean dead.",
        "8D rare-group test · seed 0 · projected into 2D",
        2,
    )
    axes = [
        point_axes(fig, left, label, bounds)
        for left, label in [(0.065, "Default count-based revival"), (0.535, "Revival disabled")]
    ]
    stars = []
    for ax in axes:
        ax.scatter(
            shown[labels != 7, 0], shown[labels != 7, 1], s=5, c=MUTED, alpha=0.3, linewidths=0
        )
        ax.scatter(
            shown[labels == 7, 0],
            shown[labels == 7, 1],
            s=20,
            c=PINK,
            edgecolors=WHITE,
            linewidths=0.3,
            zorder=3,
        )
        stars.append(
            ax.scatter(
                [], [], s=160, marker="*", c=TEAL, edgecolors=WHITE, linewidths=0.6, zorder=5
            )
        )
        point = (rare_mean - center) @ projection
        ax.scatter(
            point[0], point[1], s=260, facecolors="none", edgecolors=PINK, linewidths=1.5, zorder=4
        )
    jump = axes[0].plot([], [], color=ORANGE, linewidth=2, linestyle="--", zorder=5)[0]
    rare_id = np.linalg.norm(initial - rare_mean, axis=1).argmin()
    before = (default["centers"][revival_index - 1, rare_id] - center) @ projection
    after = (default["centers"][revival_index, rare_id] - center) @ projection
    bar, counter = progress_bar(fig)
    headline = fig.text(0.065, 0.285, "", color=WHITE, fontsize=19, weight="bold")
    detail = fig.text(0.065, 0.205, "", color=MUTED, fontsize=13, linespacing=1.6)
    fig.text(
        0.065,
        0.085,
        "Pink = the real rare group. Stars = current centroids.\n"
        "120 rare points out of 20,000: a small group with its own center.",
        color=MUTED,
        fontsize=10.5,
        linespacing=1.5,
    )

    def draw(t):
        if t < 2:
            p = 0.0
        elif t < 5:
            p = (revival_pass - 1e-8) * (t - 2) / 3
        elif t < 7:
            p = revival_pass
        elif t < 11:
            p = revival_pass + (5 - revival_pass) * (t - 7) / 4
        else:
            p = 5.0
        for artist, trace in zip(stars, [default, disabled], strict=True):
            centers = trace["centers"][trace_index(trace, p)]
            artist.set_offsets((centers - center) @ projection)
        happened = p >= revival_pass
        jump.set_data(
            [before[0], after[0]] if happened else [], [before[1], after[1]] if happened else []
        )
        bar.set_width(p / 5)
        counter.set_text(f"Data passes: {p:.3f} / 5    |    default splits: {int(happened)}")
        headline.set_text(
            "A valid rare-group centroid is reassigned."
            if happened
            else "This isolated group contains 120 of 20,000 rows."
        )
        detail.set_text(
            "Rare-group share: 0.6%   |   nominal revival cutoff: 1.25%\n"
            + (
                "The ablation keeps its centroid; default revival moves it to a busy group."
                if happened
                else "Both runs begin from the same k-means++ centroids."
            )
        )
        return fig

    return {
        "draw": draw,
        "fig": fig,
        "duration": 14,
        "provenance": {
            "kind": "actual benchmark seed replay",
            "dataset": data.name,
            "initial_centroids_sha256": sha256(initial_path),
            "seed": 0,
            "projection": "rare-mean direction plus orthogonal principal variation",
            "first_revival_data_pass": float(revival_pass),
            "trace_verified_max_error_default": default["verified_max_absolute_error"],
            "trace_verified_max_error_ablation": disabled["verified_max_absolute_error"],
        },
        "captions": [
            (
                0,
                4,
                "A 0.6% rare-group share is below the nominal 1.25% revival cutoff.",
            ),
            (
                4,
                8,
                "Default revival reassigns the centroid. The ablation preserves it.",
            ),
            (
                8,
                14,
                "For this seed, keeping the rare group's center preserves the group.",
            ),
        ],
    }


def setup_image_curation():
    from sklearn.decomposition import PCA
    from torchvision.datasets import CIFAR10

    feature_path = ROOT / "data/cifar10_resnet18.npz"
    with np.load(feature_path, allow_pickle=False) as stored:
        x, source_ids = stored["train"], stored["train_indices"]
    selection_path = ROOT / "results/curation/selected_indices/cifar10_resnet18_0.25_0_emeans.npy"
    selected = np.load(selection_path, allow_pickle=False)
    projected = PCA(2, svd_solver="randomized", random_state=0).fit_transform(x)
    raw = CIFAR10(str(ROOT / "data/raw"), train=True, download=False)
    chosen_examples = selected[np.linspace(0, len(selected) - 1, 16).astype(int)]
    mosaic = np.full((4 * 34, 4 * 34, 3), 255, dtype=np.uint8)
    for number, image_id in enumerate(source_ids[chosen_examples]):
        row, column = divmod(number, 4)
        mosaic[row * 34 : row * 34 + 32, column * 34 : column * 34 + 32] = raw.data[image_id]
    summary = read_json(ROOT / "results/curation/summary.json")
    groups = {(g["dataset"], g["fraction"], g["method"]): g for g in summary["groups"]}
    values = [
        groups[("cifar10_resnet18", fraction, method)]["test_accuracy"]["median"] * 100
        for fraction, method in [(0.25, "emeans"), (0.25, "lloyd"), (0.25, "random"), (1.0, "full")]
    ]
    fig = canvas(
        "Clustering is only the first step.",
        "Real CIFAR-10 representatives + measured downstream accuracy",
        3,
    )
    ax = fig.add_axes([0.065, 0.47, 0.4, 0.30], facecolor="#FFFFFF")
    ax.scatter(projected[:, 0], projected[:, 1], s=4, c=MUTED, alpha=0.28, linewidths=0)
    overlay = ax.scatter([], [], s=7, c=TEAL, alpha=0.65, linewidths=0)
    ax.set(xticks=[], yticks=[])
    ax.set_title("5,000 image embeddings (PCA)", color=WHITE, fontsize=13, pad=14)
    for spine in ax.spines.values():
        spine.set_color("#DDE2DB")
    gallery = fig.add_axes([0.55, 0.47, 0.385, 0.30], facecolor=BG)
    gallery.set_axis_off()
    thumbnails = gallery.imshow(mosaic, interpolation="nearest", alpha=0)
    gallery.set_title("Examples from the selected subset", color=WHITE, fontsize=12, pad=14)
    headline = fig.text(0.065, 0.405, "", color=WHITE, fontsize=17, weight="bold")
    detail = fig.text(0.065, 0.36, "", color=MUTED, fontsize=11.5)
    chart = fig.add_axes([0.13, 0.16, 0.78, 0.16], facecolor=BG)
    bars = chart.bar(range(4), [0] * 4, color=[TEAL, ORANGE, "#D4C8E8", "#BED2E5"])
    chart.set(
        ylim=(0, 100),
        xticks=range(4),
        xticklabels=["e-means", "Lloyd", "Random", "Full data"],
        yticks=[0, 50, 100],
        ylabel="Test accuracy (%)",
    )
    chart.tick_params(colors=MUTED, labelsize=10.5)
    chart.yaxis.label.set_color(MUTED)
    chart.grid(axis="y", alpha=0.12)
    for spine in chart.spines.values():
        spine.set_visible(False)
    numbers = [chart.text(i, 2, "", ha="center", color=WHITE, fontsize=11.5) for i in range(4)]
    fig.text(
        0.065,
        0.078,
        "Images: e-means seed 0. Bars: five-seed medians; full-data probe is one grid.\n"
        "No clear accuracy win. Subset selectors had 0% median rare recall on long-tail training.",
        color=MUTED,
        fontsize=9.5,
        linespacing=1.5,
    )

    def draw(t):
        reveal = clamp((t - 2) / 3)
        count = round(reveal * len(selected))
        overlay.set_offsets(projected[selected[:count]] if count else np.empty((0, 2)))
        thumbnails.set_alpha(reveal)
        if t < 3:
            headline.set_text("1. Cluster cached, frozen ResNet-18 embeddings.")
            detail.set_text("The selector does not use class labels.")
        elif t < 7:
            headline.set_text("2. Keep 1,250 representatives: 25% of training images.")
            detail.set_text(
                "Choose nearest members of occupied clusters; fill any remaining slots."
            )
        else:
            headline.set_text("3. Fit the same classifier. Measure the trade-off.")
            detail.set_text(
                "C chosen on validation accuracy; evaluate a disjoint balanced test set."
            )
        value_reveal = clamp((t - 7) / 2)
        for bar, label, value in zip(bars, numbers, values, strict=True):
            bar.set_height(value * value_reveal)
            label.set_position((bar.get_x() + bar.get_width() / 2, value * value_reveal + 3))
            label.set_text(f"{value:.1f}%" if value_reveal >= 1 else "")
        return fig

    return {
        "draw": draw,
        "fig": fig,
        "duration": 14,
        "provenance": {
            "kind": "pipeline illustration: actual selected images and measured medians",
            "feature_sha256": sha256(feature_path),
            "selection_sha256": sha256(selection_path),
            "displayed_source_indices": source_ids[chosen_examples].tolist(),
            "actual_subset_size": len(selected),
            "accuracy_percent": values,
            "image_credit": "CIFAR-10, Alex Krizhevsky, Vinod Nair and Geoffrey Hinton",
            "source": "https://www.cs.toronto.edu/~kriz/cifar.html",
        },
        "captions": [
            (0, 4, "Start from 5,000 frozen ResNet-18 embeddings of CIFAR-10 training images."),
            (
                4,
                8,
                "Keep 1,250 representatives without labels. These are real selected images.",
            ),
            (
                8,
                11,
                "Subsets reach about 81% test accuracy; full data reaches 84.5%.",
            ),
            (11, 14, "Paired intervals do not show an e-means accuracy advantage."),
        ],
    }


def setup_measured_results():
    scale = read_json(ROOT / "results/gpu-triton-scale/summary.json")["primary_5_vs_25"][0]
    cpu = read_json(ROOT / "results/cpu-general/summary.json")
    rare = next(
        p
        for p in cpu["primary_5_vs_25"]
        if p["dataset"] == "rare_isolated_8d" and p["initialization"] == "kmeans++"
    )
    fig = canvas(
        "Speed is only half the story.",
        "Completed measurements · 5 e-means epochs vs 25 Lloyd iterations",
        4,
    )
    ax = fig.add_axes([0.32, 0.46, 0.59, 0.29], facecolor=BG)
    ax.axvline(1, color=WHITE, linestyle="--", linewidth=1)
    bars = ax.barh([1, 0], [0, 0], height=0.4, color=[TEAL, ORANGE])
    ax.set(
        xlim=(0, 2),
        ylim=(-0.5, 1.5),
        yticks=[1, 0],
        yticklabels=[
            "100k x 128d GPU\nk=512, random starts\nexploratory / 5 seeds",
            "20k x 8d CPU\nk=8, k-means++\nstress case / 10 seeds",
        ],
        xlabel="e-means / Lloyd held-out MSE",
    )
    ax.tick_params(colors=MUTED, labelsize=11)
    ax.xaxis.label.set_color(MUTED)
    ax.grid(axis="x", alpha=0.12)
    for spine in ax.spines.values():
        spine.set_visible(False)
    labels = [
        ax.text(0, y, "", color=WHITE, va="center", fontsize=14, weight="bold") for y in [1, 0]
    ]
    intervals = []
    for y, case in zip([1, 0], [scale, rare], strict=True):
        m = case["test_mse_ratio"]
        line = ax.plot([m["ci_low"], m["ci_high"]], [y, y], color=WHITE, linewidth=2, zorder=5)[0]
        line.set_visible(False)
        intervals.append(line)
    fig.text(0.065, 0.35, "Larger GPU case", color=TEAL_INK, fontsize=14, weight="bold")
    fig.text(
        0.065,
        0.295,
        f"{scale['speedup']['median']:.2f}x median training speedup",
        color=WHITE,
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.065,
        0.25,
        f"95% paired interval: {scale['speedup']['ci_low']:.2f}–{scale['speedup']['ci_high']:.2f}x",
        color=MUTED,
        fontsize=12,
    )
    fig.text(
        0.065,
        0.185,
        "Curation: no clear downstream accuracy advantage.",
        color=WHITE,
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.065,
        0.09,
        "Held-out clustering loss · whiskers show 95% paired intervals.\n"
        "V1 compares with Lloyd; V2 introduces Flash-KMeans.",
        color=MUTED,
        fontsize=10.5,
        linespacing=1.5,
    )

    def draw(t):
        p = clamp((t - 1) / 3)
        for bar, label, interval, case in zip(bars, labels, intervals, [scale, rare], strict=True):
            value = case["test_mse_ratio"]["median"]
            bar.set_width(value * p)
            label.set_position((value * p + 0.03, bar.get_y() + bar.get_height() / 2))
            label.set_text(f"{value:.3f}" if p == 1 else "")
            interval.set_visible(p == 1)
        return fig

    return {
        "draw": draw,
        "fig": fig,
        "duration": 12,
        "provenance": {
            "kind": "animated reveal of completed paired summaries",
            "scale_summary_sha256": sha256(ROOT / "results/gpu-triton-scale/summary.json"),
            "rare_summary_sha256": sha256(ROOT / "results/cpu-general/summary.json"),
        },
        "captions": [
            (
                0,
                4,
                "One measured workload favors e-means; the rare-group case favors Lloyd.",
            ),
            (
                4,
                8,
                "1.28x median training speedup; the GPU baseline is a Lloyd reference.",
            ),
            (
                8,
                12,
                "Curation shows no clear accuracy advantage. All wins and losses remain available.",
            ),
        ],
    }


def stamp(seconds: float, web: bool = False) -> str:
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{'.' if web else ','}{ms:03d}"


def write_captions(path: Path, cues: list) -> None:
    srt, vtt = [], ["WEBVTT", ""]
    for i, (begin, end, text) in enumerate(cues, 1):
        srt.extend([str(i), f"{stamp(begin)} --> {stamp(end)}", text, ""])
        vtt.extend([f"{stamp(begin, True)} --> {stamp(end, True)}", text, ""])
    path.with_suffix(".srt").write_text("\n".join(srt), encoding="utf-8")
    path.with_suffix(".vtt").write_text("\n".join(vtt), encoding="utf-8")


def encode_scene(name: str, scene: dict, encoder: str) -> dict:
    movie = MEDIA / f"{name}.mp4"
    args = [
        encoder,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{SIZE}x{SIZE}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-b:v",
        "1400k",
        "-minrate",
        "1400k",
        "-maxrate",
        "1400k",
        "-bufsize",
        "2800k",
        "-x264-params",
        "nal-hrd=cbr:force-cfr=1",
        "-threads",
        "2",
        "-movflags",
        "+faststart",
        str(movie),
    ]
    process = subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    try:
        for frame in range(scene["duration"] * FPS):
            fig = scene["draw"](frame / FPS)
            fig.canvas.draw()
            rgb = np.ascontiguousarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
            process.stdin.write(rgb.tobytes())
        process.stdin.close()
        errors = process.stderr.read().decode("utf-8", errors="replace")
        if process.wait() != 0:
            raise RuntimeError(errors)
    except BaseException:
        process.kill()
        process.wait()
        raise
    scene["draw"](scene["duration"] - 0.1).savefig(
        ASSETS / f"{name}_poster.png", dpi=120, facecolor=BG
    )
    write_captions(movie, scene["captions"])
    gif = ASSETS / f"{name}.gif"
    subprocess.run(
        [
            encoder,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(movie),
            "-filter_complex",
            "fps=10,scale=640:-1:flags=lanczos,split[a][b];"
            "[a]palettegen=max_colors=160:stats_mode=diff[p];"
            "[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
            "-loop",
            "0",
            str(gif),
        ],
        check=True,
    )
    with Image.open(gif) as image:
        assert image.is_animated and image.n_frames > 1
        gif_frames = image.n_frames
        gif_duration = (
            sum(image.seek(i) or image.info.get("duration", 100) for i in range(image.n_frames))
            / 1000
        )
    assert gif.stat().st_size < 10 * 1024**2, "GIF exceeds the GitHub attachment image limit"
    subprocess.run(
        [encoder, "-v", "error", "-i", str(movie), "-f", "null", "-"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    plt.close(scene["fig"])
    return {
        "name": name,
        "seconds": scene["duration"],
        "mp4": str(movie.relative_to(ROOT)),
        "gif": str(gif.relative_to(ROOT)),
        "poster": str((ASSETS / f"{name}_poster.png").relative_to(ROOT)),
        "mp4_resolution": [SIZE, SIZE],
        "mp4_fps": FPS,
        "codec": "H.264 / yuv420p",
        "gif_resolution": [640, 640],
        "gif_frames": gif_frames,
        "gif_seconds": gif_duration,
        "mp4_bytes": movie.stat().st_size,
        "gif_bytes": gif.stat().st_size,
        "mp4_sha256": sha256(movie),
        "gif_sha256": sha256(gif),
        "provenance": scene["provenance"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        choices=["01_update_rules", "02_rare_revival", "03_image_curation", "04_measured_results"],
    )
    args = parser.parse_args()
    local_caches()
    for directory in [ASSETS, MEDIA, TEMP]:
        directory.mkdir(parents=True, exist_ok=True)
    faiss.omp_set_num_threads(4)
    encoder = imageio_ffmpeg.get_ffmpeg_exe()
    sources = [
        ("01_update_rules", setup_update_rules),
        ("02_rare_revival", setup_rare_revival),
        ("03_image_curation", setup_image_curation),
        ("04_measured_results", setup_measured_results),
    ]
    assets, cues, offset = [], [], 0
    try:
        with threadpool_limits(limits=4):
            for name, setup in sources:
                if args.only and args.only != name:
                    continue
                write_status(name)
                scene = setup()
                asset = encode_scene(name, scene, encoder)
                assets.append(asset)
                cues += [(a + offset, b + offset, text) for a, b, text in scene["captions"]]
                offset += scene["duration"]
                write_status(
                    name,
                    "clip_completed",
                    seconds=scene["duration"],
                    gif_mib=round(asset["gif_bytes"] / 2**20, 2),
                )
        if not args.only:
            listing = TEMP / "concat.txt"
            listing.write_text(
                "\n".join(f"file '{(ROOT / a['mp4']).as_posix()}'" for a in assets),
                encoding="utf-8",
            )
            combined = MEDIA / "study_explainer.mp4"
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
            write_captions(combined, cues)
            subprocess.run(
                [encoder, "-v", "error", "-i", str(combined), "-f", "null", "-"], check=True
            )
            manifest = {
                "format": "1080-square H.264 MP4 + 640-square looping GIF",
                "combined_mp4": str(combined.relative_to(ROOT)),
                "combined_seconds": offset,
                "combined_bytes": combined.stat().st_size,
                "combined_sha256": sha256(combined),
                "faiss_version": faiss.__version__,
                "script_sha256": sha256(Path(__file__)),
                "encoder": "imageio-ffmpeg 0.6.0 bundled encoder in project-local uv environment",
                "assets": assets,
            }
            (ASSETS / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        write_status("finished", "completed", rendered_clips=len(assets))
    except BaseException as error:
        write_status("render", "failed", error=str(error))
        raise


if __name__ == "__main__":
    main()

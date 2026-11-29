"""Export V2.1 measured-result explainers as GIF, MP4, posters and captions."""

# ruff: noqa: E501
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
from build_animations_v2 import BG, CARD, E_COLOR, F_COLOR, INK, MUTED, ease, text
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/v2_1/analysis/findings.json"
OVERVIEW = ROOT / "experiments/v2_1/analysis/overview.json"
ASSETS = ROOT / "docs/assets/animations/v2_1"
MEDIA = ROOT / "publishing/media/v2_1"
FPS, SECONDS = 16, 15


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def base(number, title, subtitle):
    image = Image.new("RGB", (1080, 1080), BG)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((58, 42, 166, 86), radius=12, fill=E_COLOR)
    text(draw, (112, 65), f"V2.1 / {number}", 20, INK, True, "mm")
    text(draw, (190, 51), "Clustering + image search", 22, MUTED)
    for i, line in enumerate(title.split("\n")):
        text(draw, (60, 112 + i * 64), line, 56, INK, True)
    text(draw, (60, 250), subtitle, 25, MUTED)
    draw.rounded_rectangle((60, 304, 1020, 847), radius=24, fill=CARD, outline="#DDE2DB", width=2)
    return image, draw


def bar(draw, y, label, value, maximum, color, progress, suffix="%"):
    text(draw, (94, y), label, 29, INK, True)
    draw.rounded_rectangle((94, y + 44, 780, y + 88), radius=9, fill=BG)
    width = round(686 * value / maximum * ease(progress))
    if width > 0:
        draw.rounded_rectangle((94, y + 44, 94 + width, y + 88), radius=9, fill=color)
    text(draw, (800, y + 43), f"{value:.2f}{suffix}", 34, color, True)


def training(data, overview, t):
    image, draw = base(
        "01",
        "Training speed\ndepends on the data.",
        "Validation target: Flash-KMeans at 25 iterations",
    )
    if t < 7.5:
        row = next(r for r in data["training"] if r["cell"] == ["sop", "resnet18", "fp16", 1024])
        text(draw, (94, 335), "PRODUCTS / RESNET-18 / FP16 / k=1,024", 25, MUTED, True)
        bar(draw, 397, "Flash-KMeans @25", row["flash_ms_median"], 180, F_COLOR, t / 3, " ms")
        bar(draw, 520, "e-means at target", row["emeans_ms_median"], 180, E_COLOR, t / 3, " ms")
        text(
            draw,
            (94, 695),
            f"{row['target_speedup_median']:.2f}x median paired speedup",
            46,
            E_COLOR,
            True,
        )
        text(
            draw,
            (94, 777),
            "Warm GPU clustering time · five paired runs.",
            23,
            MUTED,
        )
        text(draw, (60, 882), "E-means reached the target in 60/60 product cases.", 32, INK, True)
        text(draw, (60, 934), "It reached that target faster in 59/60 cases.", 28, MUTED)
    else:
        row = next(
            r for r in data["training"] if r["cell"] == ["flowers102", "resnet18", "fp16", 32]
        )
        text(draw, (94, 335), "FLOWERS / RESNET-18 / FP16 / k=32", 25, MUTED, True)
        bar(
            draw,
            397,
            "Flash-KMeans @25",
            row["flash_ms_median"],
            25,
            F_COLOR,
            (t - 7.5) / 2.5,
            " ms",
        )
        bar(
            draw,
            520,
            "e-means at target",
            row["emeans_ms_median"],
            25,
            E_COLOR,
            (t - 7.5) / 2.5,
            " ms",
        )
        text(draw, (94, 695), "Flash was faster in all 5 seeds.", 43, F_COLOR, True)
        text(draw, (94, 777), "E-means had slightly lower independent-test loss here.", 24, MUTED)
        text(
            draw, (60, 881), "Across all 120 pairs: 114 reached; 101 reached sooner.", 31, INK, True
        )
        text(
            draw,
            (60, 934),
            "6 target misses: Flowers + DINOv2, one seed across k/precision.",
            25,
            MUTED,
        )
    return image


def candidate(data, overview, t):
    image, draw = base(
        "02",
        "Same search budget.\nDifferent winners.",
        "Same number of candidate images checked by both indexes",
    )
    use_flash = t < 7.5
    example = overview["examples"][0 if use_flash else 1]
    subtitle = (
        "FLOWERS / DINOv2 / BF16 / k=32" if use_flash else "FLOWERS / RESNET-18 / FP16 / k=32"
    )
    text(draw, (94, 335), subtitle, 25, MUTED, True)
    progress = t / 3 if use_flash else (t - 7.5) / 2.5
    bar(draw, 395, "Flash-KMeans", example["flash_recall10_mean"], 100, F_COLOR, progress)
    bar(draw, 521, "e-means", example["emeans_recall10_mean"], 100, E_COLOR, progress)
    text(draw, (94, 683), "28 candidate images checked per query", 36, INK, True)
    text(draw, (94, 743), "R@10: at least one same-category image in the top 10.", 24, MUTED)
    text(draw, (94, 792), "Mean recall across five paired runs.", 22, MUTED)
    if use_flash:
        text(draw, (60, 882), "Flash won all 5 seeds in this condition.", 34, F_COLOR, True)
    else:
        text(draw, (60, 882), "E-means won 4 of 5 seeds in this condition.", 34, E_COLOR, True)
    text(draw, (60, 934), "Matched budgets; outcomes vary by setup.", 25, MUTED)
    return image


def encoder(data, overview, t):
    image, draw = base(
        "03",
        "Better embeddings.\nBetter matches.",
        "Exact nearest-neighbor search · same queries and gallery",
    )
    dataset = "sop" if t < 7.5 else "flowers102"
    rows = {r["encoder"]: r["exact_retrieval"] for r in data["encoders"] if r["dataset"] == dataset}
    text(
        draw,
        (94, 335),
        "CORRECT PRODUCT AMONG THE TOP 10"
        if dataset == "sop"
        else "SAME FLOWER CATEGORY AMONG THE TOP 10",
        28,
        MUTED,
        True,
    )
    progress = t / 3 if dataset == "sop" else (t - 7.5) / 2.5
    bar(
        draw,
        395,
        "ResNet-18",
        rows["resnet18"]["target_recall_at_10"] * 100,
        100,
        F_COLOR,
        progress,
    )
    bar(
        draw,
        521,
        "DINOv2-S/14",
        rows["dinov2_s14"]["target_recall_at_10"] * 100,
        100,
        E_COLOR,
        progress,
    )
    delta = 100 * (
        rows["dinov2_s14"]["target_recall_at_10"] - rows["resnet18"]["target_recall_at_10"]
    )
    text(draw, (94, 685), f"+{delta:.2f} percentage points", 47, E_COLOR, True)
    text(draw, (94, 773), "Same held-out queries and gallery within each dataset.", 24, MUTED)
    text(
        draw,
        (60, 882),
        "3,000 queries: find the same product."
        if dataset == "sop"
        else "510 queries: find the same flower category.",
        32,
        INK,
        True,
    )
    text(
        draw,
        (60, 934),
        "A stronger embedding makes similar images easier to find.",
        22,
        MUTED,
    )
    return image


def latency(data, overview, t):
    image, draw = base(
        "04",
        "Same time budget.\nDifferent winners.",
        "Choose on calibration queries. Check on new queries.",
    )
    if t < 7.5:
        text(draw, (94, 335), "SOP / RESNET-18 / FP16 / k=256", 26, MUTED, True)
        text(draw, (94, 410), "0.10 ms p95 ceiling", 58, INK, True)
        text(draw, (94, 520), "+8.17 pp", 88, E_COLOR, True)
        text(draw, (94, 626), "e-means median paired R@10 advantage", 32, INK, True)
        text(draw, (94, 708), "More buckets fit the allowance in four seeds.", 27, MUTED)
        text(draw, (94, 768), "Both met the test ceiling in all five seeds.", 25, MUTED)
    else:
        text(draw, (94, 335), "SOP / DINOv2 / FP16 / k=1,024", 26, MUTED, True)
        text(draw, (94, 410), "0.25 ms p95 ceiling", 58, INK, True)
        text(draw, (94, 520), "+2.23 pp", 88, F_COLOR, True)
        text(draw, (94, 626), "Flash median paired R@10 advantage", 32, INK, True)
        text(draw, (94, 708), "Flash won four of five optimizer seeds.", 27, MUTED)
        text(draw, (94, 768), "Both met the test ceiling in all five seeds.", 25, MUTED)
    text(draw, (60, 882), "Same time limit. Different search settings.", 31, INK, True)
    text(
        draw,
        (60, 934),
        "Settings chosen on calibration queries, checked on new queries.",
        24,
        MUTED,
    )
    return image


def encode(name, function, data, overview):
    encoder_exe = imageio_ffmpeg.get_ffmpeg_exe()
    movie = MEDIA / (name + ".mp4")
    process = subprocess.Popen(
        [
            encoder_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1080x1080",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "2",
            "-movflags",
            "+faststart",
            str(movie),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for frame in range(FPS * SECONDS):
            process.stdin.write(function(data, overview, frame / FPS).tobytes())
        process.stdin.close()
        error = process.stderr.read().decode("utf-8", errors="replace")
        if process.wait() != 0:
            raise RuntimeError(error)
    except BaseException:
        process.kill()
        process.wait()
        raise
    poster = ASSETS / (name + "_poster.png")
    function(data, overview, 14).save(poster)
    gif = ASSETS / (name + ".gif")
    subprocess.run(
        [
            encoder_exe,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(movie),
            "-filter_complex",
            "fps=8,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=3",
            "-loop",
            "0",
            str(gif),
        ],
        check=True,
    )
    with Image.open(gif) as value:
        if not value.is_animated or value.n_frames < 80:
            raise ValueError("Invalid animated GIF")
    subprocess.run([encoder_exe, "-v", "error", "-i", str(movie), "-f", "null", "-"], check=True)
    cues = {
        "training": [
            "Products, ResNet-18, FP16, 1,024 clusters: Flash took 170.47 milliseconds; selected e-means took 43.66. Median paired speedup: 3.90 times.",
            "Flowers, ResNet-18, FP16, 32 clusters: Flash was faster in all five seeds. Across all conditions e-means reached 114 of 120 targets, and reached 101 sooner.",
        ],
        "candidate": [
            "Flowers with DINOv2, BF16, 32 clusters: examining 28 gallery vectors per query favored Flash in all five seeds. Bars show mean category hit rate at ten.",
            "Flowers with ResNet-18, FP16, 32 clusters: the same 28-candidate budget favored e-means in four of five seeds.",
        ],
        "encoder": [
            "Exact product search: ResNet-18 reached 64.57 percent R at ten; DINOv2 reached 68.27 percent on the same fixed queries and gallery.",
            "Exact flower-category search: 93.53 versus 100 percent R at ten. DINOv2 finds a same-category image among ten results for each of the 510 queries.",
        ],
        "latency": [
            "At a 0.10 millisecond p95 ceiling, products with ResNet-18, FP16 and 256 clusters favored e-means by a median paired 8.17 percentage points. More buckets fit the allowance.",
            "At a 0.25 millisecond p95 ceiling, products with DINOv2, FP16 and 1,024 clusters favored Flash by 2.23 points. Each index chooses how many buckets fit the time budget.",
        ],
    }[function.__name__]
    captions = [
        "WEBVTT",
        "",
        "00:00.000 --> 00:07.500",
        cues[0],
        "",
        "00:07.500 --> 00:15.000",
        cues[1],
        "",
    ]
    (MEDIA / (name + ".vtt")).write_text("\n".join(captions), encoding="utf-8")
    (MEDIA / (name + ".srt")).write_text(
        f"1\n00:00:00,000 --> 00:00:07,500\n{cues[0]}\n\n2\n00:00:07,500 --> 00:00:15,000\n{cues[1]}\n",
        encoding="utf-8",
    )
    return {
        "name": name,
        "gif": gif.relative_to(ROOT).as_posix(),
        "mp4": movie.relative_to(ROOT).as_posix(),
        "poster": poster.relative_to(ROOT).as_posix(),
        "seconds": SECONDS,
        "gif_sha256": sha(gif),
        "mp4_sha256": sha(movie),
        "gif_bytes": gif.stat().st_size,
        "interpretation": "Animated reveal of completed measurements, not optimizer motion or elapsed-time playback.",
    }


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    MEDIA.mkdir(parents=True, exist_ok=True)
    data, overview = json.loads(SOURCE.read_text()), json.loads(OVERVIEW.read_text())
    (ASSETS / "source_findings.json").write_bytes(SOURCE.read_bytes())
    (ASSETS / "render_source.py").write_bytes(Path(__file__).read_bytes())
    assets = []
    for name, function in [
        ("v21_01_training_boundaries", training),
        ("v21_02_equal_candidates", candidate),
        ("v21_03_encoders", encoder),
        ("v21_04_latency_ceilings", latency),
    ]:
        print("Rendering " + name, flush=True)
        assets.append(encode(name, function, data, overview))
    manifest = {
        "status": "complete",
        "source_findings_sha256": sha(SOURCE),
        "source_overview_sha256": sha(OVERVIEW),
        "renderer_sha256": sha(Path(__file__)),
        "assets": assets,
    }
    (ASSETS / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "clips": len(assets)}), flush=True)


if __name__ == "__main__":
    main()

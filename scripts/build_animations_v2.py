"""Render evidence-backed V2 explainers; no clustering fits or synthetic trajectories.

Uses Pillow and the encoder already installed in the project-local uv environment.
Playback reveals completed measurements; its duration never represents training time.
"""
# ruff: noqa: E501
# Caption cues retain one readable logical line; they wrap in the caption player.

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import zipfile
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "experiments/v2_flash/analysis/analysis.json"
ASSETS = ROOT / "docs/assets/animations/v2"
MEDIA = ROOT / "publishing/media/v2"
CACHE = ROOT / ".cache/animation-render-v2"
SIZE, FPS = 1080, 24
BG, CARD, INK, MUTED = "#F7F6F2", "#FFFFFF", "#29343D", "#657174"
E_COLOR, F_COLOR, PURPLE, BLUE = "#A9D3C0", "#EBC3AC", "#D4C8E8", "#BED2E5"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=80)
def font(size, bold=False):
    path = Path("C:/Windows/Fonts/seguisb.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf")
    if not path.exists():
        import matplotlib

        path = (
            Path(matplotlib.get_data_path())
            / "fonts/ttf"
            / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        )
    return ImageFont.truetype(str(path), size)


def text(draw, xy, value, size=28, color=INK, bold=False, anchor=None):
    color = {E_COLOR: "#356657", F_COLOR: "#875642", PURPLE: "#6C588D", BLUE: "#4C6781"}.get(
        color, color
    )
    draw.text(xy, str(value), font=font(size, bold), fill=color, anchor=anchor)


def ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def base(number, title, subtitle):
    image = Image.new("RGB", (SIZE, SIZE), BG)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((64, 50, 145, 89), radius=12, fill=E_COLOR)
    text(draw, (104, 70), f"V2 / {number}", size=20, color=INK, bold=True, anchor="mm")
    text(draw, (168, 55), "Clustering + product search", 23, MUTED)
    for line_no, line in enumerate(title.split("\n")):
        text(draw, (64, 113 + line_no * 65), line, 57, INK, True)
    text(draw, (64, 244), subtitle, 25, MUTED)
    return image, draw


def panel(draw, box):
    draw.rounded_rectangle(box, radius=25, fill=CARD, outline="#DDE2DB", width=2)


def bar(draw, label, value, maximum, y, color, progress, suffix, width=540):
    text(draw, (94, y + 11), label, 29, MUTED, True)
    left = 285
    draw.rounded_rectangle((left, y + 11, left + width, y + 45), radius=10, fill="#EAEDE7")
    length = width * max(0, min(1, value / maximum)) * progress
    if length > 1:
        draw.rounded_rectangle(
            (left, y + 11, left + length, y + 45), radius=min(10, length / 2), fill=color
        )
    text(draw, (992, y + 27), suffix, 30, color, True, anchor="rm")


def training(data, t):
    row = next(
        r
        for r in data["crossing_groups"]
        if r["precision"] == "fp16" and r["workload"] == "natural" and r["k"] == 1024
    )
    image, draw = base(
        "01",
        "Less training.\nThe same loss target.",
        "Natural workload  |  1,024 clusters  |  FP16",
    )
    panel(draw, (64, 300, 1016, 840))
    if t < 5:
        text(draw, (94, 332), "PASSES THROUGH THE TRAINING DATA", 27, MUTED, True)
        progress = ease(t / 2.8)
        bar(draw, "Flash-KMeans", 25, 25, 400, F_COLOR, progress, "25")
        bar(
            draw,
            "e-means",
            row["epochs"]["value"],
            25,
            495,
            E_COLOR,
            progress,
            f"{row['epochs']['value']:.1f}",
        )
        text(draw, (94, 640), "Both meet the Flash@25", 42, INK, True)
        text(draw, (94, 694), "validation-loss target.", 42, INK, True)
        text(draw, (94, 776), "Epoch count: median of five independent fits.", 24, MUTED)
    else:
        text(draw, (94, 332), "WARM GPU TRAINING TIME", 27, MUTED, True)
        progress = ease((t - 5) / 2.6)
        bar(
            draw,
            "Flash-KMeans",
            row["flash_ms"]["value"],
            180,
            400,
            F_COLOR,
            progress,
            f"{row['flash_ms']['value']:.1f} ms",
        )
        bar(
            draw,
            "e-means",
            row["emeans_ms"]["value"],
            180,
            495,
            E_COLOR,
            progress,
            f"{row['emeans_ms']['value']:.1f} ms",
        )
        text(draw, (94, 611), f"{row['speedup']['value']:.2f}x", 110, E_COLOR, True)
        text(draw, (390, 650), "median paired speedup", 32, INK, True)
        text(draw, (94, 776), "Uploads, warmup and scoring are excluded.", 24, MUTED)
    text(draw, (64, 880), "All 60 paired cases reached the target faster.", 34, INK, True)
    text(draw, (64, 930), "One fixed dataset, two distributions, three precisions.", 25, MUTED)
    return image


def precision(data, t):
    image, draw = base(
        "02",
        "FP32 changes\nthe baseline.",
        "Natural workload  |  1,024 clusters  |  same loss target",
    )
    for index, dtype in enumerate(["fp16", "bf16", "fp32"]):
        row = next(
            r
            for r in data["crossing_groups"]
            if r["precision"] == dtype and r["workload"] == "natural" and r["k"] == 1024
        )
        top = 300 + index * 180
        panel(draw, (64, top, 1016, top + 165))
        progress = ease((t - index * 3) / 2)
        text(draw, (94, top + 12), dtype.upper(), 28, BLUE if dtype != "fp32" else PURPLE, True)
        if progress > 0:
            text(
                draw,
                (986, top + 15),
                f"{row['speedup']['value']:.2f}x paired speedup",
                26,
                MUTED,
                anchor="ra",
            )
        bar(
            draw,
            "Flash",
            row["flash_ms"]["value"],
            1000,
            top + 45,
            F_COLOR,
            progress,
            f"{row['flash_ms']['value']:.1f} ms",
        )
        bar(
            draw,
            "e-means",
            row["emeans_ms"]["value"],
            1000,
            top + 104,
            E_COLOR,
            progress,
            f"{row['emeans_ms']['value']:.1f} ms",
        )
    text(draw, (64, 868), "The largest ratio uses a slower baseline.", 34, INK, True)
    text(draw, (64, 919), "FP32 brought little consistent loss improvement.", 28, MUTED)
    text(draw, (64, 957), "Identical 0-1,000 ms bar scale. IEEE FP32; TF32 off.", 22, MUTED)
    return image


def search(data, t):
    probes = [1, 4, 16, 64]
    index = min(3, int(t / 3.5))
    row = next(
        r
        for r in data["search_groups"]
        if r["precision"] == "fp16"
        and r["workload"] == "natural"
        and r["k"] == 1024
        and r["nprobe"] == probes[index]
    )
    image, draw = base(
        "03", "Where Flash finds\nmore products.", "Natural workload  |  1,024 clusters  |  FP16"
    )
    text(draw, (64, 292), "INDEX BUCKETS SEARCHED PER QUERY", 25, MUTED, True)
    for i, probe in enumerate(probes):
        left = 64 + i * 242
        draw.rounded_rectangle(
            (left, 335, left + 220, 408), radius=18, fill=BLUE if i == index else CARD
        )
        text(draw, (left + 110, 371), str(probe), 41, INK if i == index else MUTED, True, "mm")
    panel(draw, (64, 440, 1016, 840))
    text(draw, (94, 466), "CORRECT PRODUCT IN TOP 10 RESULTS", 27, MUTED, True)
    progress = ease((t % 3.5) / 0.7)
    f = row["flash_product_recall_at_10"] * 100
    e = row["emeans_product_recall_at_10"] * 100
    bar(draw, "Flash", f, 70, 530, F_COLOR, progress, f"{f:.2f}%")
    bar(draw, "e-means", e, 70, 618, E_COLOR, progress, f"{e:.2f}%")
    delta = row["product_recall_at_10_delta_pp"]["value"]
    if index == 0:
        headline = f"Flash ahead by {abs(delta):.2f} points"
        detail = "Flash won all five seeds in this condition."
    else:
        headline = f"Mean e-means difference: {delta:+.2f} pp"
        detail = "More buckets reduce misses; search costs rise."
    text(draw, (94, 721), headline, 36, F_COLOR if delta < 0 else E_COLOR, True)
    text(draw, (94, 783), detail, 25, MUTED)
    text(draw, (64, 869), "Lower clustering loss did not guarantee", 32, INK, True)
    text(draw, (64, 911), "higher product recall.", 32, INK, True)
    text(
        draw,
        (64, 958),
        "Five-seed mean recall. Equal buckets can scan different row counts.",
        22,
        MUTED,
    )
    return image


def revival(data, t):
    row = next(
        r
        for r in data["revival_diagnostic"]
        if r["workload"] == "category_long_tail" and r["k"] == 1024
    )
    image, draw = base(
        "04",
        "Revival depends\non the data.",
        "Controlled ablations  |  different datasets and metrics",
    )
    panel(draw, (64, 300, 1016, 552))
    text(draw, (94, 320), "V1: ISOLATED SYNTHETIC RARE GROUP", 26, BLUE, True)
    text(draw, (94, 373), "Default revival", 32, MUTED)
    text(draw, (982, 368), "0% rare recall", 38, F_COLOR, True, "ra")
    text(draw, (94, 435), "Revival disabled", 32, MUTED)
    text(draw, (982, 430), "100% rare recall", 38, E_COLOR, True, "ra")
    text(draw, (94, 506), "CPU / k=8 / k-means++ / median over 10 seeds", 24, MUTED)
    panel(draw, (64, 575, 1016, 864))
    text(draw, (94, 595), "V2: LONG-TAIL PRODUCT EMBEDDINGS", 26, BLUE, True)
    p = ease((t - 3) / 2)
    if p > 0:
        text(
            draw,
            (94, 638),
            f"+{row['no_revival_vs_default_mse_percent']['value']:.2f}%",
            91,
            F_COLOR,
            True,
        )
        text(draw, (94, 743), "validation loss without revival", 34, INK, True)
        text(draw, (94, 807), "BF16 / k=1,024 / both methods at 5 epochs / 5 seeds", 23, MUTED)
    else:
        text(draw, (94, 690), "Does the same fix help real embeddings?", 33, MUTED)
    text(draw, (64, 902), "Disabling revival was not a universal fix.", 33, INK, True)
    text(draw, (64, 949), "V2 loss worsened in all 20 matched ablation runs.", 26, MUTED)
    return image


SCENES = [
    (
        "v2_01_training",
        training,
        [
            (
                0,
                5,
                "FP16, natural product embeddings, 1,024 clusters. Flash uses 25 passes; e-means reaches the validation-loss target in a median 2 epochs.",
            ),
            (
                5,
                10,
                "Median warm GPU fit times: Flash 167.3 ms; e-means 44.4 ms. Median paired speedup: 3.74x.",
            ),
            (
                10,
                14,
                "E-means reached the target faster in all 60 paired cases. Uploads, warmup and scoring are excluded.",
            ),
        ],
    ),
    (
        "v2_02_precision",
        precision,
        [
            (
                0,
                4,
                "Compare both algorithms in FP16, BF16 and IEEE FP32 at the same validation-loss target.",
            ),
            (4, 8, "FP16: Flash 167.3 ms, e-means 44.4 ms. BF16: Flash 181.8 ms, e-means 41.8 ms."),
            (
                8,
                11,
                "FP32: Flash 982.4 ms, e-means 60.9 ms. The larger ratio uses a slower FP32 baseline.",
            ),
            (
                11,
                14,
                "FP32 gave little consistent loss improvement. These are median warm GPU times, not end-to-end pipeline timings.",
            ),
        ],
    ),
    (
        "v2_03_search_tradeoff",
        search,
        [
            (
                0,
                3.5,
                "Search one index bucket: Flash finds a correct product in the top ten for 35.87% of queries, versus 34.81% with e-means. Flash wins all five seeds.",
            ),
            (
                3.5,
                7,
                "Searching four buckets raises product recall for both methods. The index lists can contain different numbers of images.",
            ),
            (7, 10.5, "At 16 buckets, recall is similar: Flash 60.73%, e-means 60.92%."),
            (
                10.5,
                14,
                "Searching 64 buckets reduces misses further. Better clustering loss did not ensure better product search.",
            ),
        ],
    ),
    (
        "v2_04_revival",
        revival,
        [
            (
                0,
                4,
                "In the V1 isolated synthetic rare-group test, default revival lost the rare group; disabling revival preserved it.",
            ),
            (
                4,
                9,
                "In V2 long-tail product embeddings, disabling revival increased validation loss by 2.50% at 1,024 clusters and five BF16 epochs.",
            ),
            (
                9,
                14,
                "The datasets and metrics differ. All 20 V2 matched ablations had worse loss without revival; the earlier synthetic failure did not recur.",
            ),
        ],
    ),
]


def timestamp(seconds, vtt=False):
    total = round(seconds * 1000)
    hours, total = divmod(total, 3600000)
    minutes, total = divmod(total, 60000)
    seconds, millis = divmod(total, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02}{'.' if vtt else ','}{millis:03}"


def captions(path, cues):
    srt, vtt = [], ["WEBVTT", ""]
    for index, (begin, end, value) in enumerate(cues, 1):
        srt += [str(index), f"{timestamp(begin)} --> {timestamp(end)}", value, ""]
        vtt += [f"{timestamp(begin, True)} --> {timestamp(end, True)}", value, ""]
    path.with_suffix(".srt").write_text("\n".join(srt), encoding="utf-8")
    path.with_suffix(".vtt").write_text("\n".join(vtt), encoding="utf-8")


def encode(name, draw_frame, data, encoder):
    movie = MEDIA / (name + ".mp4")
    command = [
        encoder,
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
        "-pix_fmt",
        "yuv420p",
        "-b:v",
        "1800k",
        "-minrate",
        "1800k",
        "-maxrate",
        "1800k",
        "-bufsize",
        "3600k",
        "-x264-params",
        "nal-hrd=cbr:force-cfr=1",
        "-threads",
        "2",
        "-movflags",
        "+faststart",
        str(movie),
    ]
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    try:
        for frame in range(14 * FPS):
            process.stdin.write(draw_frame(data, frame / FPS).tobytes())
        process.stdin.close()
        error = process.stderr.read().decode("utf-8", errors="replace")
        if process.wait() != 0:
            raise RuntimeError(error)
    except BaseException:
        process.kill()
        process.wait()
        raise
    poster = ASSETS / (name + "_poster.png")
    poster_time = 1.4 if name == "v2_03_search_tradeoff" else 13.8
    draw_frame(data, poster_time).save(poster)
    # Export four review frames at semantic transitions for contact-sheet inspection.
    for index, at in enumerate([1, 5.5, 9, 13.8]):
        draw_frame(data, at).resize((540, 540), Image.Resampling.LANCZOS).save(
            CACHE / f"{name}_{index}.png"
        )
    gif = ASSETS / (name + ".gif")
    subprocess.run(
        [
            encoder,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(movie),
            "-filter_complex",
            "fps=10,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160:stats_mode=diff[p];"
            "[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
            "-loop",
            "0",
            str(gif),
        ],
        check=True,
    )
    with Image.open(gif) as image:
        if not image.is_animated or image.n_frames < 10:
            raise RuntimeError("Invalid animated GIF")
        duration = (
            sum(image.seek(i) or image.info.get("duration", 100) for i in range(image.n_frames))
            / 1000
        )
    if gif.stat().st_size >= 10 * 1024**2:
        raise RuntimeError("GIF exceeds 10 MiB target")
    subprocess.run([encoder, "-v", "error", "-i", str(movie), "-f", "null", "-"], check=True)
    return {
        "name": name,
        "seconds": 14,
        "gif_seconds": duration,
        "mp4": movie.relative_to(ROOT).as_posix(),
        "gif": gif.relative_to(ROOT).as_posix(),
        "poster": poster.relative_to(ROOT).as_posix(),
        "mp4_bytes": movie.stat().st_size,
        "gif_bytes": gif.stat().st_size,
        "mp4_sha256": sha(movie),
        "gif_sha256": sha(gif),
        "mp4_format": "1080x1080, 24fps, H.264, yuv420p, faststart",
        "gif_format": "640x640, 10fps target, looping",
        "interpretation": "Animated reveal of completed measurements; not a training trajectory or wall-clock replay",
    }


def write_status(phase, state="running", **fields):
    value = {"status": state, "phase": phase, "worker_pid": os.getpid(), **fields}
    (MEDIA / "render-status.json").write_text(json.dumps(value, indent=2), encoding="utf-8")
    print(json.dumps(value), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="Only render static review frames")
    args = parser.parse_args()
    for directory in [ASSETS, MEDIA, CACHE]:
        directory.mkdir(parents=True, exist_ok=True)
    data = read(ANALYSIS)
    if data["audit"]["status"] != "passed":
        raise RuntimeError("V2 measurements must pass the independent audit")
    # Verify V1 percentages before reusing them in the geometry-dependent revival explanation.
    v1_path = ROOT / "results/cpu-general/runs.jsonl"
    v1 = [json.loads(line) for line in v1_path.read_text().splitlines()]
    for algorithm, expected in [("emeans", 0), ("emeans_no_revival", 1)]:
        sample = [
            r["rare_recall"]
            for r in v1
            if r["dataset"] == "rare_isolated_8d"
            and r["initialization"] == "kmeans++"
            and r["algorithm"] == algorithm
            and r["budget"] == 5
        ]
        if len(sample) != 10 or float(np.median(sample)) != expected:
            raise RuntimeError("V1 evidence no longer supports the revival clip")
    if args.preview:
        for name, draw_frame, _ in SCENES:
            for index, at in enumerate([1, 5.5, 9, 13.8]):
                draw_frame(data, at).save(CACHE / f"{name}_preview_{index}.png")
        print("Preview frames rendered.")
        return
    # Pin the exact input and renderer used, independently of later publication updates.
    (ASSETS / "source_analysis.json").write_bytes(ANALYSIS.read_bytes())
    source_zip = ASSETS / "render_source.zip"
    with zipfile.ZipFile(source_zip, "w", zipfile.ZIP_DEFLATED) as source:
        source.write(Path(__file__), "scripts/build_animations_v2.py")
        source.write(ANALYSIS, "experiments/v2_flash/analysis/analysis.json")
    encoder = imageio_ffmpeg.get_ffmpeg_exe()
    try:
        assets, combined_cues = [], []
        for index, (name, draw_frame, cues) in enumerate(SCENES):
            write_status(name)
            asset = encode(name, draw_frame, data, encoder)
            captions(MEDIA / (name + ".mp4"), cues)
            assets.append(asset)
            combined_cues.extend([(a + index * 14, b + index * 14, value) for a, b, value in cues])
        listing = CACHE / "concat.txt"
        listing.write_text(
            "\n".join(f"file '{(ROOT / a['mp4']).as_posix()}'" for a in assets), encoding="utf-8"
        )
        combined = MEDIA / "v2_explainer.mp4"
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
        captions(combined, combined_cues)
        subprocess.run([encoder, "-v", "error", "-i", str(combined), "-f", "null", "-"], check=True)
        manifest = {
            "status": "complete",
            "source_analysis_sha256": sha(ANALYSIS),
            "source_v1_rare_runs_sha256": sha(v1_path),
            "script_sha256": sha(__file__),
            "render_source_zip_sha256": sha(source_zip),
            "combined_mp4": combined.relative_to(ROOT).as_posix(),
            "combined_seconds": 56,
            "combined_bytes": combined.stat().st_size,
            "combined_sha256": sha(combined),
            "encoder": "imageio-ffmpeg 0.6.0 bundled encoder in the project-local uv environment",
            "third_party_image_pixels": False,
            "assets": assets,
        }
        (ASSETS / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        write_status("finished", "complete", rendered_clips=len(assets), combined_seconds=56)
    except BaseException as error:
        write_status("render", "failed", error=str(error))
        raise


if __name__ == "__main__":
    main()

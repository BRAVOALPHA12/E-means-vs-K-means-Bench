"""Combine existing measured-result clips without changing any original video."""

import json
import re
import subprocess

import imageio_ffmpeg
from build_animations_v2 import captions
from build_animations_v21 import ASSETS, MEDIA, ROOT, sha


def parse_srt(path, offset=0):
    cues = []
    for block in path.read_text(encoding="utf-8-sig").strip().split("\n\n"):
        lines = block.splitlines()
        if len(lines) < 3:
            continue
        stamps = re.findall(r"(\d+):(\d+):(\d+),(\d+)", lines[1])
        if len(stamps) == 2:
            values = [
                int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000 for h, m, s, ms in stamps
            ]
            cues.append((values[0] + offset, values[1] + offset, " ".join(lines[2:])))
    return cues


def main():
    manifest = json.loads((ASSETS / "manifest.json").read_text())
    cache = ROOT / ".cache/animation-render-v21"
    cache.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    movie = MEDIA / "study_explainer_v21.mp4"
    listing = cache / "v21_concat.txt"
    listing.write_text(
        "".join("file '" + (ROOT / a["mp4"]).as_posix() + "'\n" for a in manifest["assets"]),
        encoding="utf-8",
    )
    subprocess.run(
        [
            ffmpeg,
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
            str(movie),
        ],
        check=True,
    )
    cues = []
    for index, asset in enumerate(manifest["assets"]):
        cues += parse_srt((ROOT / asset["mp4"]).with_suffix(".srt"), index * 15)
    captions(movie, cues)
    combined = ROOT / "publishing/media/study_explainer_v1_v2_v21.mp4"
    listing.write_text(
        "".join(
            "file '" + path.as_posix() + "'\n"
            for path in [ROOT / "publishing/media/study_explainer_v1_v2.mp4", movie]
        ),
        encoding="utf-8",
    )
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "21",
            "-r",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "2",
            "-movflags",
            "+faststart",
            str(combined),
        ],
        check=True,
    )
    captions(
        combined,
        parse_srt(ROOT / "publishing/media/study_explainer_v1_v2.srt")
        + [(a + 108, b + 108, c) for a, b, c in cues],
    )
    for path in [movie, combined]:
        subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-f", "null", "-"], check=True)
    manifest["combined"] = [
        {"path": p.relative_to(ROOT).as_posix(), "seconds": seconds, "sha256": sha(p)}
        for p, seconds in [(movie, 60), (combined, 168)]
    ]
    manifest["render_source"] = "docs/assets/animations/v2_1/render_source.py"
    if sha(ROOT / manifest["render_source"]) != manifest["renderer_sha256"]:
        raise ValueError("The original rendered source snapshot changed")
    (ASSETS / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "v21_seconds": 60, "all_versions_seconds": 168}))


if __name__ == "__main__":
    main()

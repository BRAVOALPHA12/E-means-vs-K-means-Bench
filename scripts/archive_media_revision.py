"""Preserve the current share assets before a presentation-only refresh."""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
target = ROOT / "archives/media-copy-before-refresh/previous-media.zip"
target.parent.mkdir(parents=True, exist_ok=True)
if not target.exists():
    paths = [
        ROOT / "scripts" / name
        for name in ["build_animations.py", "build_animations_v2.py", "build_animations_v21.py"]
    ]
    paths += [
        p
        for folder in ["docs/assets/animations", "publishing/media"]
        for p in (ROOT / folder).rglob("*")
        if p.is_file()
        and p.suffix in {".gif", ".png", ".mp4", ".srt", ".vtt", ".json", ".py", ".zip"}
    ]
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(ROOT).as_posix())
    print("Previous media archived.")

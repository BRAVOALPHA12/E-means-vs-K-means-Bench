"""Refresh share-media wording, combine exports and verify the release artifacts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from build_release import build, posts, preserve_measurements

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".cache/media-copy-refresh"


def status(phase, **details):
    WORK.mkdir(parents=True, exist_ok=True)
    value = {"status": "running", "phase": phase, "worker_pid": os.getpid(), **details}
    path = WORK / "status.json"
    temporary = path.with_suffix(".writing")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)
    print(json.dumps(value), flush=True)


def render(script):
    with (WORK / (Path(script).stem + ".log")).open("w", encoding="utf-8") as stream:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script)],
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return script


def main():
    before_posts = posts()
    before_data = preserve_measurements()
    try:
        status("rendering", total_versions=3)
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [
                pool.submit(render, name)
                for name in [
                    "build_animations.py",
                    "build_animations_v2.py",
                    "build_animations_v21.py",
                ]
            ]
            completed = []
            for job in as_completed(jobs):
                completed.append(job.result())
                status("rendering", completed_versions=completed, total_versions=3)
        status("combined_videos")
        from build_publication_v2 import combine_video
        from combine_v21_media import main as combine_all

        combine_video()
        combine_all()
        if posts() != before_posts or preserve_measurements() != before_data:
            raise RuntimeError("A post or measured result changed during media refresh")
        status("release_bundles")
        build()
        from verify_release import main as verify

        verify()
        status(
            "finished",
            status="complete",
            clips=12,
            post_drafts_unchanged=True,
            measurements_unchanged=True,
        )
    except BaseException as error:
        status("stopped", status="failed", error=str(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()

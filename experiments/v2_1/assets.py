"""Explicit project-local assets, pinned source revision and safe extraction."""

from __future__ import annotations

import hashlib
import re
import stat
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

import requests
from common import DATA, PLAN, budget_guard, read, sha, write

FLOWERS = {
    "102flowers.tgz": "52808999861908f626f3c1f4e79d11fa",
    "imagelabels.mat": "e0620be6f572b9609742df49c70aed4d",
    "setid.mat": "a5357ecc9cb78c4bef273ce3793fc85c",
}


def safe_target(root, name):
    member = PurePosixPath(name)
    if member.is_absolute() or ".." in member.parts or ":" in name or "\\" in name:
        raise ValueError("Unsafe archive path: " + name)
    target = (Path(root) / Path(*member.parts)).resolve()
    if not target.is_relative_to(Path(root).resolve()):
        raise ValueError("Archive path escapes destination")
    return target


def download(url, destination, expected_md5=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if expected_md5 and sha(destination, "md5") != expected_md5:
            raise ValueError("Existing asset checksum mismatch: " + destination.name)
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with requests.get(url, headers=headers, stream=True, timeout=(20, 90)) as response:
        response.raise_for_status()
        if offset and response.status_code != 206:
            offset = 0
        if response.status_code == 206 and not response.headers.get("Content-Range", "").startswith(
            f"bytes {offset}-"
        ):
            raise RuntimeError("Incorrect HTTP resume offset")
        with partial.open("ab" if offset else "wb") as stream:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    stream.write(chunk)
    if expected_md5 and sha(partial, "md5") != expected_md5:
        raise ValueError("Downloaded asset MD5 mismatch: " + destination.name)
    partial.replace(destination)


def extract_flowers(archive, destination):
    destination = Path(destination)
    with tarfile.open(archive, "r:gz") as source:
        members = source.getmembers()
        images = [m for m in members if m.isfile()]
        if len(images) != 8189:
            raise ValueError("Flowers archive does not contain 8,189 images")
        for member in members:
            if member.isdir():
                safe_target(destination, member.name).mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile() or not re.fullmatch(r"jpg/image_\d{5}\.jpg", member.name):
                raise ValueError("Unexpected Flowers archive entry")
            target = safe_target(destination, member.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.stat().st_size != member.size:
                with source.extractfile(member) as stream, target.open("wb") as output:
                    import shutil

                    shutil.copyfileobj(stream, output, 1024 * 1024)


def extract_dino(archive, destination, revision):
    destination = Path(destination)
    prefix = "dinov2-" + revision + "/"
    with zipfile.ZipFile(archive) as source:
        if source.testzip() is not None:
            raise ValueError("DINOv2 source archive CRC mismatch")
        for member in source.infolist():
            if not member.filename.startswith(prefix):
                raise ValueError("Source archive is not the pinned DINOv2 revision")
            name = member.filename[len(prefix) :]
            if not name:
                continue
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError("Source archive contains a symlink")
            target = safe_target(destination, name)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                expected = hashlib.sha256(source.read(member)).hexdigest()
                if not target.exists() or sha(target) != expected:
                    with source.open(member) as stream, target.open("wb") as output:
                        import shutil

                        shutil.copyfileobj(stream, output, 1024 * 1024)


def prepare():
    budget_guard()
    flower_root = DATA / "assets/flowers102"
    records = {}
    for filename, digest in FLOWERS.items():
        path = flower_root / filename
        url = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/" + filename
        download(url, path, digest)
        records[filename] = {
            "url": url,
            "md5": digest,
            "sha256": sha(path),
            "bytes": path.stat().st_size,
        }
    extract_flowers(flower_root / "102flowers.tgz", flower_root)
    from PIL import Image

    for path in sorted((flower_root / "jpg").glob("*.jpg")):
        with Image.open(path) as image:
            image.verify()
    config = PLAN["encoders"]["dinov2_s14"]
    revision = config["revision"]
    code_zip = DATA / "assets" / ("dinov2-" + revision + ".zip")
    source_url = f"https://codeload.github.com/facebookresearch/dinov2/zip/{revision}"
    download(source_url, code_zip)
    source_root = DATA / "vendor" / ("dinov2-" + revision)
    extract_dino(code_zip, source_root, revision)
    weights = DATA / "models/dinov2_vits14_pretrain.pth"
    download(config["weight_url"], weights)
    records["dinov2"] = {
        "revision": revision,
        "source_url": source_url,
        "source_zip_sha256": sha(code_zip),
        "source_files_sha256": {
            p.relative_to(source_root).as_posix(): sha(p) for p in sorted(source_root.rglob("*.py"))
        },
        "source_directory": str(source_root),
        "weight_url": config["weight_url"],
        "weights_path": str(weights),
        "weights_sha256": sha(weights),
        "weights_hash_policy": (
            "Record SHA256 on first HTTPS download; reuse only the exact recorded bytes. "
            "No author-published SHA256 is asserted."
        ),
    }
    location = DATA / "assets/receipt.json"
    if location.exists() and read(location)["assets"] != records:
        raise ValueError("Asset identity differs from previous preparation receipt")
    write(location, {"status": "ready", "assets": records, "flowers_images_verified": 8189})

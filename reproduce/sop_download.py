"""Resumable official SOP download, checksum validation and safe local extraction."""

from __future__ import annotations

import argparse
import csv
import ftplib
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import requests
from common import OUT, RAW
from PIL import Image

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parent

DATA = RAW / "sop"
ARCHIVE = DATA / "Stanford_Online_Products.zip"
PARTIAL = DATA / "Stanford_Online_Products.zip.part"
EXTRACTED = DATA / "extracted"
STATUS = OUT / "download_status.json"
EXPECTED_BYTES = 3083860082
EXPECTED_SHA256 = "b04fa78210e69fab050ce73939550e1cd0f96890bdd98ec9fee732c3b756ef48"
CHECKSUM_SOURCE = "https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/datasets/stanford_online_products/checksums.tsv"
HTTPS_URL = "https://ftp.cs.stanford.edu/cs/cvgl/Stanford_Online_Products.zip"
DRIVE_ID = "1TclrpQOF_ullUP99wk_gjGN8pKvtErG8"
DRIVE_URL = "https://drive.google.com/uc?export=download&id=" + DRIVE_ID
FTP_URL = "ftp://cs.stanford.edu/cs/cvgl/Stanford_Online_Products.zip"
_state = {}
_lock = threading.RLock()


def utc():
    return datetime.now(timezone.utc).isoformat()


def status(state=None, phase=None, **extra):
    with _lock:
        if state is not None:
            _state["status"] = state
        if phase is not None:
            _state["phase"] = phase
        _state.update(extra)
        candidates = list(DATA.glob("Stanford_Online_Products.zip*.part"))
        downloaded = (
            ARCHIVE.stat().st_size
            if ARCHIVE.exists()
            else max((p.stat().st_size for p in candidates if p.exists()), default=0)
        )
        _state.update(
            worker_pid=os.getpid(),
            updated_utc=utc(),
            downloaded_bytes=downloaded,
            expected_bytes=EXPECTED_BYTES,
            progress_percent=round(100 * downloaded / EXPECTED_BYTES, 2),
        )
        STATUS.parent.mkdir(parents=True, exist_ok=True)
        temporary = STATUS.with_suffix(".writing")
        temporary.write_text(json.dumps(_state, indent=2), encoding="utf-8")
        temporary.replace(STATUS)


def heartbeat(stop):
    while not stop.wait(5):
        status()


def download_https():
    offset = PARTIAL.stat().st_size if PARTIAL.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with requests.get(HTTPS_URL, headers=headers, stream=True, timeout=(15, 45)) as response:
        response.raise_for_status()
        if "text/html" in response.headers.get("Content-Type", ""):
            raise RuntimeError("Stanford HTTPS endpoint returned HTML rather than the archive")
        if offset and response.status_code != 206:
            offset = 0
        if response.status_code == 206 and not response.headers.get("Content-Range", "").startswith(
            f"bytes {offset}-"
        ):
            raise RuntimeError("Incorrect HTTP range response")
        with PARTIAL.open("ab" if offset else "wb") as stream:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    stream.write(chunk)
    PARTIAL.replace(ARCHIVE)


def download_drive():
    # Run gdown as a child so a stalled connection can be stopped without losing its part file.
    command = [
        sys.executable,
        "-m",
        "gdown",
        "--no-cookies",
        "--continue",
        "--quiet",
        "--output",
        str(ARCHIVE),
        DRIVE_URL,
    ]
    child = subprocess.Popen(command, cwd=DATA)
    last_size, last_change = -1, time.monotonic()
    try:
        while child.poll() is None:
            parts = list(DATA.glob("Stanford_Online_Products.zip*.part"))
            size = max((p.stat().st_size for p in parts if p.exists()), default=0)
            if size != last_size:
                last_size, last_change = size, time.monotonic()
            if time.monotonic() - last_change > 300:
                raise TimeoutError("Google Drive download made no progress for five minutes")
            time.sleep(5)
        if child.returncode != 0 or not ARCHIVE.exists():
            raise RuntimeError(f"Official Google Drive mirror exited with code {child.returncode}")
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def download_ftp():
    offset = PARTIAL.stat().st_size if PARTIAL.exists() else 0
    with ftplib.FTP("cs.stanford.edu", timeout=30) as ftp:
        ftp.login("anonymous", "anonymous@")
        ftp.voidcmd("TYPE I")
        remote = "/cs/cvgl/Stanford_Online_Products.zip"
        if ftp.size(remote) != EXPECTED_BYTES:
            raise RuntimeError("Official FTP archive size differs from the pinned checksum record")
        with PARTIAL.open("ab" if offset else "wb") as stream:
            ftp.retrbinary(
                "RETR " + remote,
                stream.write,
                blocksize=1024 * 1024,
                rest=offset if offset else None,
            )
    PARTIAL.replace(ARCHIVE)


def validate_archive():
    status("verifying", "archive_sha256", source_sha256=EXPECTED_SHA256)
    if ARCHIVE.stat().st_size != EXPECTED_BYTES:
        raise RuntimeError(f"Archive size is {ARCHIVE.stat().st_size}; expected {EXPECTED_BYTES}")
    digest = hashlib.sha256()
    with ARCHIVE.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != EXPECTED_SHA256:
        raise RuntimeError("Archive SHA256 does not match the TensorFlow Datasets checksum")
    return digest.hexdigest()


def extract():
    status("extracting", "zip_integrity_and_extraction")
    EXTRACTED.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("ZIP integrity check failed")
        members = archive.infolist()
        total_bytes = sum(m.file_size for m in members)
        status(extracted_bytes_expected=total_bytes, zip_members=len(members))
        for count, member in enumerate(members, 1):
            name = PurePosixPath(member.filename)
            if (
                name.is_absolute()
                or ".." in name.parts
                or ":" in member.filename
                or "\\" in member.filename
            ):
                raise RuntimeError(f"Unsafe ZIP path: {member.filename}")
            if stat.S_ISLNK(member.external_attr >> 16):
                raise RuntimeError("Archive contains a symlink")
            destination = (EXTRACTED / Path(*name.parts)).resolve()
            if not destination.is_relative_to(EXTRACTED.resolve()):
                raise RuntimeError("ZIP path escapes the dataset directory")
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists() or destination.stat().st_size != member.file_size:
                    with archive.open(member) as source, destination.open("wb") as target:
                        shutil.copyfileobj(source, target, length=1024 * 1024)
            if count % 1000 == 0:
                status(extracted_members=count)
    return total_bytes


def validate_dataset():
    directory = EXTRACTED / "Stanford_Online_Products"
    status("validating", "metadata_and_image_files")
    counts, classes, all_paths, image_ids, superclasses = {}, {}, set(), set(), set()
    for split, expected_count in [("train", 59551), ("test", 60502)]:
        path = directory / f"Ebay_{split}.txt"
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        reader = csv.DictReader((" ".join(s.split()) for s in lines if s.strip()), delimiter=" ")
        records = list(reader)
        if len(records) != expected_count:
            raise RuntimeError(f"{split}: {len(records)} rows instead of {expected_count}")
        counts[split], classes[split] = len(records), set()
        for index, row in enumerate(records, 1):
            relative = PurePosixPath(row["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError("Unsafe metadata image path")
            filename = directory / Path(*relative.parts)
            if row["path"] in all_paths or row["image_id"] in image_ids:
                raise RuntimeError("Duplicate image across metadata splits")
            all_paths.add(row["path"])
            image_ids.add(row["image_id"])
            classes[split].add(int(row["class_id"]))
            superclasses.add(int(row["super_class_id"]))
            with Image.open(filename) as image:
                image.verify()
            if index % 2000 == 0:
                status(validation_split=split, validated_images=len(all_paths))
    if classes["train"] & classes["test"]:
        raise RuntimeError("Official product classes overlap between train and test")
    assert len(classes["train"]) == 11318 and len(classes["test"]) == 11316
    assert len(all_paths) == 120053 and len(superclasses) == 12
    return {
        "train_images": counts["train"],
        "test_images": counts["test"],
        "total_images": len(all_paths),
        "product_classes": 22634,
        "superclasses": len(superclasses),
        "all_listed_images_verified": True,
        "official_class_splits_disjoint": True,
        "dataset_directory": str(directory),
    }


def probe():
    for url in [HTTPS_URL, "https://drive.google.com/file/d/" + DRIVE_ID + "/view"]:
        try:
            response = requests.get(
                url, headers={"Range": "bytes=0-0"}, stream=True, timeout=(10, 15)
            )
            print(
                json.dumps(
                    {
                        "url": url,
                        "http_status": response.status_code,
                        "content_type": response.headers.get("Content-Type"),
                        "content_length": response.headers.get("Content-Length"),
                        "content_range": response.headers.get("Content-Range"),
                    }
                ),
                flush=True,
            )
            response.close()
        except Exception as error:
            print(json.dumps({"url": url, "error": str(error)}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.probe:
        probe()
        return
    DATA.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(DATA).free < 8 * 1024**3:
        raise RuntimeError(
            "At least 8 GiB of free workspace is required for archive and extraction"
        )
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    source_used, started = None, time.monotonic()
    try:
        status(
            "starting",
            "download",
            started_utc=utc(),
            archive=str(ARCHIVE),
            checksum_source=CHECKSUM_SOURCE,
            expected_sha256=EXPECTED_SHA256,
        )
        if not ARCHIVE.exists():
            errors = []
            for attempt in range(1, 7):
                for source, download in [
                    (HTTPS_URL, download_https),
                    (DRIVE_URL, download_drive),
                    (FTP_URL, download_ftp),
                ]:
                    status("downloading", "download", source=source, attempt=attempt)
                    try:
                        download()
                        source_used = source
                        break
                    except Exception as error:
                        errors.append({"source": source, "attempt": attempt, "error": str(error)})
                        status(last_error=str(error), recent_errors=errors[-6:])
                        print(json.dumps(errors[-1]), flush=True)
                if ARCHIVE.exists():
                    break
                for _ in range(6):
                    time.sleep(5)
            if not ARCHIVE.exists():
                raise RuntimeError("All official dataset download endpoints failed after retries")
        checksum = validate_archive()
        extracted_bytes = extract()
        validation = validate_dataset()
        receipt = {
            "status": "ready",
            "ready_utc": utc(),
            "source": source_used,
            "archive_bytes": EXPECTED_BYTES,
            "archive_sha256": checksum,
            "checksum_source": CHECKSUM_SOURCE,
            "extracted_bytes": extracted_bytes,
            "elapsed_seconds": time.monotonic() - started,
            **validation,
        }
        (DATA / "dataset_ready.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        status("ready", "finished", receipt=str(DATA / "dataset_ready.json"), **validation)
        print(json.dumps(receipt), flush=True)
    except BaseException as error:
        status("failed", "stopped", error=str(error))
        raise
    finally:
        stop.set()


if __name__ == "__main__":
    main()

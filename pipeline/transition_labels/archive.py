"""Publish immutable private artifacts from the campus mirror into one regional bucket."""

import argparse
import base64
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import google_crc32c
from google.api_core.exceptions import PreconditionFailed
from google.cloud import storage
from google.oauth2.credentials import Credentials

from .common import save
from .records import validate_location
from . import spool_io

BUCKET = "pranav-us-east5"
REGION = "us-east5"
PREFIX = "droid_transition_terra_v1"


def put(bucket, path, key):
    size = path.stat().st_size
    sha = hashlib.sha256()
    crc = google_crc32c.Checksum()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            sha.update(b)
            crc.update(b)
    h = sha.hexdigest()
    c = base64.b64encode(crc.digest()).decode("ascii")
    blob = bucket.blob(PREFIX + "/" + key)
    blob.metadata = {"sha256": h}
    try:
        blob.upload_from_filename(
            str(path), if_generation_match=0, checksum="crc32c", timeout=120
        )
    except PreconditionFailed:
        pass
    blob.reload()
    if (blob.size, blob.crc32c, (blob.metadata or {}).get("sha256")) != (size, c, h):
        raise RuntimeError("An immutable archive object disagrees: " + key)
    return dict(
        uri=f"gs://{bucket.name}/{blob.name}",
        generation=str(blob.generation),
        sha256=h,
        size=size,
        crc32c=c,
    )


def publish(root, bucket, folder):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    receipt = json.loads((folder / "receipt.json").read_text())
    if (folder / "archive.json").exists():
        return
    result = {
        "num": int(folder.name),
        "protocol": receipt["protocol"],
        "valid": receipt["valid"],
        "files": {},
    }
    prefix = f"annotations/{folder.name}/"
    for name in ("responses.jsonl.gz", "labels.jsonl", "errors.jsonl", "receipt.json"):
        result["files"][name] = put(bucket, folder / name, prefix + name)
    retries = folder / "capacity-rejections.jsonl.gz"
    if retries.is_file():
        result["files"][retries.name] = put(bucket, retries, prefix + retries.name)
    if receipt["valid"]:
        table = pq.read_table(folder / "labeled.parquet")
        if table.num_rows != receipt["valid"]:
            raise ValueError("Partial label file")
        for fold in ("train", "val"):
            selected = table.filter(pc.equal(table["fold"], fold))
            if not len(selected):
                continue
            path = folder / (fold + ".parquet")
            tmp = path.with_suffix(".partial")
            pq.write_table(
                selected,
                tmp,
                compression="zstd",
                row_group_size=24,
                use_dictionary=["source", "fold"],
                write_statistics=["seq", "source", "fold"],
            )
            os.replace(tmp, path)
            result[fold] = {**put(bucket, path, prefix + path.name), "n": len(selected)}
        if sum(result.get(f, {}).get("n", 0) for f in ("train", "val")) != len(table):
            raise ValueError("Unknown fold")
    save(folder / "archive.pending.json", result)
    put(bucket, folder / "archive.pending.json", prefix + "archive.json")
    os.replace(folder / "archive.pending.json", folder / "archive.json")
    # All original TFRecords, per-example JSONL, raw API replies and receipts
    # remain on RAID. The training bytes are now checksum-verified in GCS.
    for name in ("labeled.parquet", "train.parquet", "val.parquet"):
        (folder / name).unlink(missing_ok=True)
    spool_io.release(
        root,
        int(folder.name),
        root / "packs" / f"transitions-{int(folder.name):06d}.parquet",
        image_pack=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--token-stdin", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--pin-inventory", action="store_true")
    a = p.parse_args()
    root = a.root
    client = storage.Client(
        project="rail-tpus",
        credentials=Credentials(sys.stdin.readline().strip())
        if a.token_stdin
        else None,
    )
    bucket = client.get_bucket(BUCKET)
    validate_location(REGION, bucket.location, bucket.location_type)
    if a.pin_inventory:
        for name in (
            "source_manifest.json",
            "catalog.json",
            "catalog.sqlite",
            "query_plan.jsonl",
            "support_plan.jsonl",
        ):
            put(bucket, root / name, "inventory/" + name)
    todo = [
        p.parent
        for p in sorted((root / "labels").glob("*/receipt.json"))
        if not (p.parent / "archive.json").exists()
    ]
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(lambda p: publish(root, bucket, p), todo))

    def publish_meter(p):
        entry = put(bucket, p, f"annotations/{p.parent.name}/metering.json")
        save(p.parent / "meter-archive.json", entry)

    with ThreadPoolExecutor(a.workers) as pool:
        list(
            pool.map(
                publish_meter,
                (
                    p
                    for p in (root / "labels").glob("*/metering.json")
                    if not (p.parent / "meter-archive.json").exists()
                ),
            )
        )
    for name in (
        "prefix-cache-trial",
        "prefix-cache-decision",
        "prefix-cache-flex-trial",
        "prefix-cache-flex-decision",
        "prefix-cache-flex-recheck-v2-trial",
        "prefix-cache-flex-recheck-v2-decision",
        "unfundable-flex-row-v1",
    ):
        path = root / (name + ".json")
        marker = root / (name + "-archive.json")
        if path.is_file() and not marker.exists():
            save(marker, put(bucket, path, "inventory/" + path.name))
    print("Published and verified", len(todo), "new regional result packs", flush=True)


if __name__ == "__main__":
    main()

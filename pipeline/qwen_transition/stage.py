"""One-time ingress from a campus host; immutable, same-region release assets."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from google.cloud import storage
from google.oauth2.credentials import Credentials

from pipeline.transition_labels.archive import BUCKET, REGION, put
from pipeline.transition_labels.common import digest, save
from pipeline.transition_labels.records import validate_location
from .example import REVISION


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--kind",
        choices=(
            "tokenizer",
            "manifest",
            "gold",
            "runtime",
            "weights",
            "weight-metadata",
            "code",
            "gate",
        ),
        required=True,
    )
    p.add_argument("path", type=Path)
    p.add_argument("--record", type=Path, required=True)
    p.add_argument("--tag")
    a = p.parse_args()
    credential = sys.stdin.readline().strip()
    if not credential:
        raise ValueError("Expected short-lived cloud credential on stdin")
    bucket = storage.Client(
        project="rail-tpus", credentials=Credentials(credential)
    ).get_bucket(BUCKET)
    validate_location(REGION, bucket.location, bucket.location_type)
    if a.kind == "weights":
        if (
            not a.path.is_dir()
            or not (a.path / "_METADATA").is_file()
            or not (a.path / "manifest.ocdbt").is_file()
        ):
            raise ValueError("Expected finalized Orbax items directory")
        files = sorted(f for f in a.path.rglob("*") if f.is_file())
        base = f"qwen/{REVISION}/scanned/0/items/"
    elif a.kind == "weight-metadata":
        files = [
            a.path / name for name in ("_CHECKPOINT_METADATA", "commit_success.txt")
        ]
        if (
            a.path.name != "0"
            or not (a.path / "items" / "_METADATA").is_file()
            or not all(f.is_file() for f in files)
        ):
            raise ValueError("Missing finalized step-zero metadata")
        base = f"qwen/{REVISION}/scanned/0/"
    elif a.kind == "tokenizer":
        names = (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "preprocessor_config.json",
        )
        files = [a.path / n for n in names]
        base = f"qwen/{REVISION}/tokenizer/"
    else:
        files = [a.path]
        base = {
            "runtime": "runtime/",
            "manifest": "manifests/",
            "gold": "gold/",
            "code": "source/",
            "gate": "qualification/",
        }[a.kind]
        if a.tag:
            if not all(c.isalnum() or c in "-_" for c in a.tag):
                raise ValueError("Invalid version tag")
            base += a.tag + "/"

    def copy(path):
        name = path.relative_to(a.path).as_posix() if a.path.is_dir() else path.name
        return name, put(bucket, path, base + name)

    with ThreadPoolExecutor(8) as pool:
        entries = dict(pool.map(copy, files))
    record = {"kind": a.kind, "revision": REVISION, "entries": entries}
    save(a.record, record)
    print(
        "Verified",
        len(entries),
        a.kind,
        "files:",
        put(bucket, a.record, "releases/" + digest(record) + ".json")["uri"],
    )


if __name__ == "__main__":
    main()

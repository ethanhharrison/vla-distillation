"""Read the campus mirror once. Publish an index only for byte-verified regional shards."""

import argparse
import base64
import itertools
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import google_crc32c

from .common import digest, lines, save, save_lines
from .data import SOURCES, decode
from .records import next_record


class CheckedFile:
    def __init__(self, raw):
        self.raw = raw
        self.crc = google_crc32c.Checksum()

    def read(self, n):
        data = self.raw.read(n)
        self.crc.update(data)
        return data


def scan(args):
    entry, mirror, output = args
    source = entry["source"]
    relative = Path(source) / Path(entry["uri"]).name
    path = (mirror / relative).resolve(strict=True)
    stat = path.stat()
    if stat.st_size != entry["size"] or not path.is_relative_to(mirror):
        raise ValueError(f"Wrong mirror file {relative}")
    revision = [stat.st_size, stat.st_mtime_ns]
    key = digest([1, entry["uri"], entry["generation"], entry["crc32c"], revision])
    dst = output / "parts" / key
    if (dst / "verified.json").exists():
        return dst
    if not entry["crc32c"] or not int(entry["generation"]) > 0:
        raise ValueError("Unversioned shard")
    rows, excluded = [], []
    with path.open("rb", buffering=8 << 20) as stream:
        checked = CheckedFile(stream)
        for idx in itertools.count():
            offset = stream.tell()
            raw = next_record(checked)
            if raw is None:
                break
            try:
                f, m, keep = decode(raw, source)
                del f, keep
            except ValueError as err:
                excluded.append(
                    dict(record_index=idx, offset=offset, reason=str(err)[:200])
                )
                continue
            if m is not None:
                rows.append(
                    dict(
                        **m,
                        record_index=idx,
                        offset=offset,
                        ref=dict(uri=str(path), revision=revision),
                        origin=entry["uri"],
                        generation=entry["generation"],
                        origin_crc32c=entry["crc32c"],
                        original_uri=entry.get("origin_uri"),
                        original_generation=entry.get("origin_generation"),
                    )
                )
            else:
                excluded.append(
                    dict(
                        record_index=idx,
                        offset=offset,
                        reason="short_or_no_aligned_camera",
                    )
                )
            del raw
    if (
        base64.b64encode(checked.crc.digest()).decode() != entry["crc32c"]
        or path.stat().st_mtime_ns != revision[1]
    ):
        raise ValueError(f"Regional CRC32C or revision mismatch: {relative}")
    save_lines(dst / "episodes.jsonl", rows)
    save_lines(dst / "excluded.jsonl", excluded)
    save(
        dst / "verified.json",
        dict(
            shard=entry, revision=revision, eligible=len(rows), excluded=len(excluded)
        ),
    )
    return dst


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--mirror", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text())
    entries = manifest["files"]
    if len({(r["source"], Path(r["uri"]).name) for r in entries}) != len(entries) or {
        r["source"] for r in entries
    } != set(SOURCES):
        raise ValueError("Invalid shard set")
    mirror = a.mirror.resolve(strict=True)
    root = a.out.resolve()
    for s in SOURCES:
        wanted = {Path(r["uri"]).name for r in entries if r["source"] == s}
        if wanted != {p.name for p in (mirror / s).glob("*.tfrecord")}:
            raise ValueError(f"Incomplete mirror: {s}")
    random.Random(241130).shuffle(entries)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    with ProcessPoolExecutor(a.workers) as pool:
        parts = list(pool.map(scan, ((e, mirror, root) for e in entries)))
    save_lines(
        root / "episodes.jsonl",
        itertools.chain.from_iterable(lines(d / "episodes.jsonl") for d in parts),
    )
    save(
        root / "manifest.json",
        dict(
            manifest_sha=digest(manifest),
            shards=[json.loads((d / "verified.json").read_text()) for d in parts],
        ),
    )


if __name__ == "__main__":
    main()

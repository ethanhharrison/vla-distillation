"""Random-access frame offsets in checksum-verified, uncompressed partner TFRecords.

The generated Example API returns bytes, not on-disk locations. Walk only the
length-delimited fields of its published protobuf schema to locate camera JPEGs.
Use the generated TensorProto parser for the motion tensor; compare kept rows
and episode sizes against the independent complete TFRecord index.
"""

import argparse
import functools
import hashlib
import mmap
import os
import sqlite3
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from google.protobuf.internal.decoder import _DecodeVarint

from .common import lines
from .data import VEL, retained


def fields(buf, start, end):
    while start < end:
        tag, start = _DecodeVarint(buf, start)
        if tag & 7 != 2:
            raise ValueError("Unexpected wire type in Example/map/BytesList envelope")
        n, start = _DecodeVarint(buf, start)
        stop = start + n
        if stop > end:
            raise ValueError("Protobuf field past parent boundary")
        yield tag >> 3, start, stop
        start = stop


def sole(buf, start, end, number):
    items = list(fields(buf, start, end))
    if len(items) != 1 or items[0][0] != number:
        raise ValueError("Unexpected partner Example schema")
    return items[0][1:]


def feature_spans(buf, start, end, names):
    f0, f1 = sole(buf, start, end, 1)
    out = {}
    for tag, lo, hi in fields(buf, f0, f1):
        if tag != 1:
            continue
        d = {k: (a, b) for k, a, b in fields(buf, lo, hi)}
        if 1 not in d or 2 not in d:
            raise ValueError("Malformed Features map")
        a, b = d[1]
        name = buf[a:b].decode()
        if name not in names:
            continue
        if name in out:
            raise ValueError("Duplicate feature key")
        a, b = sole(buf, *d[2], 1)
        out[name] = [(p, q - p) for k, p, q in fields(buf, a, b) if k == 1]
    return out


def make(dbdir):
    dst = dbdir / "frames-v1.sqlite"
    if dst.exists():
        return
    rows = list(lines(dbdir / "episodes.jsonl"))
    tmp = dst.with_suffix(".partial-" + str(os.getpid()))
    db = sqlite3.connect(tmp)
    try:
        db.execute(
            "CREATE TABLE frames(idx INTEGER PRIMARY KEY,keep BLOB NOT NULL,s1 BLOB,s2 BLOB,w BLOB NOT NULL)"
        )
        if rows:
            import tensorflow as tf
            from tensorflow.core.framework.tensor_pb2 import TensorProto

            with (
                Path(rows[0]["ref"]["uri"]).open("rb") as f,
                mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm,
            ):
                stat = os.fstat(f.fileno())
                if [stat.st_size, stat.st_mtime_ns] != rows[0]["ref"]["revision"]:
                    raise ValueError("Mirror changed")
                for r in rows:
                    base = r["offset"] + 12
                    names = {*r["cameras"], "wrist_image"}
                    if r["source"] != "roboarena":
                        names.add(VEL)
                    spans = feature_spans(
                        mm,
                        base,
                        base + struct.unpack_from("<Q", mm, r["offset"])[0],
                        names,
                    )
                    vel = None
                    if VEL in names:
                        ((a, n),) = spans[VEL]
                        vel = tf.make_ndarray(TensorProto.FromString(mm[a : a + n]))
                    keep = retained(r["source"], r["n"], vel)
                    if (
                        hashlib.sha256(keep.astype("<i8").tobytes()).hexdigest()
                        != r["keep_hash"]
                    ):
                        raise ValueError("Motion timeline mismatch")
                    cams = []
                    for name in ("shoulder_image_1", "shoulder_image_2", "wrist_image"):
                        if name not in names:
                            cams.append(None)
                            continue
                        locations = spans[name]
                        if len(locations) != r["n"]:
                            raise ValueError("Frame count mismatch")
                        # No assumption about JPEG quality; verify actual JPEG framing at the first nonempty frame.
                        for pos, n in locations:
                            if n:
                                if mm[pos : pos + 2] != b"\xff\xd8":
                                    raise ValueError("Camera payload is not a JPEG")
                                break
                        cams.append(np.asarray(locations, dtype="<u8").tobytes())
                    db.execute(
                        "INSERT INTO frames VALUES(?,?,?,?,?)",
                        (r["record_index"], keep.astype("<u4").tobytes(), *cams),
                    )
        db.commit()
        db.close()
        os.replace(tmp, dst)
    finally:
        db.close()
        tmp.unlink(missing_ok=True)


@functools.lru_cache(32)
def connection(part):
    return sqlite3.connect(
        f"file:{part}/frames-v1.sqlite?mode=ro&immutable=1", uri=True
    )


@functools.lru_cache(32)
def source(path):
    return open(path, "rb")


def raw_pair(part, row, anchor, shoulder):
    if shoulder not in row["cameras"]:
        raise ValueError("Unaligned shoulder")
    col = {"shoulder_image_1": "s1", "shoulder_image_2": "s2"}[shoulder]
    value = (
        connection(str(part))
        .execute(f"SELECT keep,{col},w FROM frames WHERE idx=?", (row["record_index"],))
        .fetchone()
    )
    keep = np.frombuffer(value[0], "<u4")
    if not 0 <= anchor < len(keep) - 30:
        raise IndexError(anchor)
    start, end = int(keep[anchor]), int(keep[anchor + 30])
    ext, wrist = (np.frombuffer(v, "<u8").reshape(-1, 2) for v in value[1:])
    f = source(row["ref"]["uri"])
    stat = os.fstat(f.fileno())
    if [stat.st_size, stat.st_mtime_ns] != row["ref"]["revision"]:
        raise ValueError("Mirror changed after indexing")
    result = []
    for cam, idx in ((ext, start), (wrist, start), (ext, end), (wrist, end)):
        p, n = map(int, cam[idx])
        raw = os.pread(f.fileno(), n, p)
        if not n or len(raw) != n or raw[:2] != b"\xff\xd8":
            raise ValueError("Missing or corrupt selected JPEG")
        result.append(raw)
    return start, end, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    parts = sorted(x.parent for x in (args.index / "parts").glob("*/verified.json"))
    if not parts:
        raise ValueError("No verified shards")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    with ProcessPoolExecutor(args.workers) as pool:
        for _ in pool.map(make, parts):
            pass
    print("Frame-indexed", len(parts), "verified shards", flush=True)


if __name__ == "__main__":
    main()

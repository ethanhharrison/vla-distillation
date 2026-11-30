"""Deterministic, source-balanced campaign plan and immutable, JPEG-containing Arrow shards."""

import argparse
import hashlib
import json
import os
import random
import shutil
import sqlite3
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pipeline.dense_description.imaging import DEFAULT_ROTATE_180_CAMERAS, process_image
from .common import digest, lines, save
from .data import SOURCES, SLOTS
from .jpeg_index import raw_pair
from . import spool_io

SEED = 20261130
PACK = 240  # 80 windows per source in every complete API file.


def schedule(rows, count, seed=SEED):
    """Independent source and shoulder RNGs. Sparse Fisher-Yates inside each trajectory."""

    def choices(source):
        rng = random.Random(digest([seed, source]))
        pool = sorted(
            (r for r in rows if r["source"] == source), key=lambda r: r["identity"]
        )
        used = defaultdict(int)
        swaps = defaultdict(dict)
        while pool:
            rng.shuffle(pool)
            survivors = []
            for r in pool:
                key = r["identity"]
                left = r["eligible"] - used[key]
                i = rng.randrange(left)
                m = swaps[key]
                a = m.get(i, i)
                m[i] = m.get(left - 1, left - 1)
                used[key] += 1
                cam = rng.choice(r["cameras"])
                yield r, a, cam, digest([key, a, cam, 30, r["keep_hash"]])[:24]
                if left > 1:
                    survivors.append(r)
                else:
                    del swaps[key]
            pool = survivors

    streams = [choices(s) for s in SOURCES]
    for i in range(count):
        entry = next(streams[i % 3], None)
        if entry is None:
            raise ValueError("A source exhausted unique eligible windows")
        yield entry


def catalog(index, dest, excluded, count, seed=SEED):
    if dest.exists():
        raise FileExistsError(dest)
    if not (index / "manifest.json").exists():
        raise ValueError("Full regional mirror index is not sealed")
    rows = {}
    duplicates = []
    for d in sorted((index / "parts").iterdir()):
        if not (d / "verified.json").exists():
            continue
        for row in lines(d / "episodes.jsonl"):
            ident = row["identity"]
            if ident in excluded:
                continue
            if ident in rows:
                old = rows[ident]
                # The same physical trajectory can have exports in different splits.
                # Record the duplicate instead of allowing it to appear in validation twice.
                if (old["keep_hash"], old["n"], old["cameras"]) != (
                    row["keep_hash"],
                    row["n"],
                    row["cameras"],
                ):
                    raise ValueError(
                        f"Conflicting trajectory identity: {ident} ({old['origin']}, {row['origin']})"
                    )
                duplicates.append([ident, row["origin"], row["record_index"]])
                continue
            row["part"] = str(d)
            rows[ident] = row
    ordered = list(rows.values())
    val = set()
    for s in SOURCES:
        keys = sorted(
            (r["identity"] for r in ordered if r["source"] == s),
            key=lambda k: digest(["split-v1", seed, k]),
        )
        if len(keys) < 2:
            raise ValueError("Insufficient eligible trajectories")
        val.update(keys[: max(1, round(len(keys) * 0.01))])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        tmp = Path(td) / "plan.sqlite"
        db = sqlite3.connect(tmp)
        db.executescript("""CREATE TABLE episode(k INTEGER PRIMARY KEY,identity TEXT UNIQUE,v TEXT NOT NULL,fold TEXT NOT NULL);
        CREATE TABLE sample(seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL,k INTEGER NOT NULL,a INTEGER NOT NULL,cam TEXT NOT NULL);
        CREATE TABLE meta(v TEXT NOT NULL);""")
        positions = {r["identity"]: j for j, r in enumerate(ordered)}
        db.executemany(
            "INSERT INTO episode VALUES(?,?,?,?)",
            (
                (
                    j,
                    r["identity"],
                    json.dumps(r),
                    "val" if r["identity"] in val else "train",
                )
                for j, r in enumerate(ordered)
            ),
        )
        db.executemany(
            "INSERT INTO sample VALUES(?,?,?,?,?)",
            (
                (seq, sid, positions[r["identity"]], a, cam)
                for seq, (r, a, cam, sid) in enumerate(schedule(ordered, count, seed))
            ),
        )
        summary = dict(
            algorithm="balanced-without-replacement-v1",
            plan_only=count,
            seed=seed,
            manifest_sha=digest(json.loads((index / "manifest.json").read_text())),
            duplicates=duplicates,
            excluded=sorted(excluded),
            eligible_trajectories={
                s: sum(r["source"] == s for r in ordered) for s in SOURCES
            },
            val_trajectories={
                s: sum(r["identity"] in val and r["source"] == s for r in ordered)
                for s in SOURCES
            },
        )
        db.execute("INSERT INTO meta VALUES(?)", (json.dumps(summary),))
        db.commit()
        db.close()
        os.replace(tmp, dest)
        save(dest.with_suffix(".json"), summary)


def packs_path(root, number):
    return root / f"transitions-{number:06d}.parquet"


def build_pack(args):
    import pyarrow as pa
    import pyarrow.parquet as pq

    dbpath, root, num = args
    path = packs_path(root, num)
    if path.exists():
        return path
    external = spool_io.target(root.parent, num, image_pack=True)
    if shutil.disk_usage(root).free < min_headroom(root) or (
        external is not None
        and shutil.disk_usage(external.parent).free < 120 * (1 << 30)
    ):
        raise RuntimeError("Staging volume below reserved free space")
    db = sqlite3.connect(f"file:{dbpath}?mode=ro&immutable=1", uri=True)
    items = db.execute(
        "SELECT seq,id,a,cam,fold,v FROM sample JOIN episode USING(k) WHERE seq>=? AND seq<? ORDER BY seq",
        (num * PACK, (num + 1) * PACK),
    ).fetchall()
    db.close()
    if not items:
        raise IndexError(num)
    out = []
    for seq, sid, a, cam, fold, v in items:
        r = json.loads(v)
        start, end, raw = raw_pair(r["part"], r, a, cam)
        jpeg = [
            process_image(b, c, DEFAULT_ROTATE_180_CAMERAS, 1.5)
            for b, c in zip(raw, [cam, "wrist_image"] * 2, strict=True)
        ]
        meta = {
            k: r[k]
            for k in (
                "origin",
                "generation",
                "origin_crc32c",
                "original_uri",
                "original_generation",
                "identity",
                "org",
                "record_index",
                "offset",
                "keep_hash",
                "n",
                "eligible",
            )
        }
        meta.update(
            shoulder=cam,
            retained_start=a,
            retained_end=a + 30,
            native_start=start,
            native_end=end,
            nominal_fps=15,
            native_start_s=start / 15,
            native_end_s=end / 15,
            removed_rows_between=end - start - 30,
            jpeg_sha256={
                k: hashlib.sha256(b).hexdigest()
                for k, b in zip(SLOTS, jpeg, strict=True)
            },
        )
        out.append(
            dict(
                seq=seq,
                id=sid,
                source=r["source"],
                fold=fold,
                provenance=json.dumps(meta, separators=(",", ":")),
                **dict(zip(SLOTS, jpeg, strict=True)),
            )
        )
    temporary = (external or path).with_suffix(f".partial-{os.getpid()}")
    try:
        pq.write_table(
            pa.Table.from_pylist(out),
            temporary,
            compression="zstd",
            row_group_size=24,
            use_dictionary=["source", "fold"],
            write_statistics=["seq", "source", "fold"],
        )
        spool_io.install(temporary, path, external)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def min_headroom(root):
    return 80 * (1 << 30)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("plan")
    c.add_argument("--index", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--exclude", type=Path, action="append", required=True)
    c.add_argument("--count", type=int, required=True)
    b = sub.add_parser("packs")
    b.add_argument("--catalog", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--start", type=int, required=True)
    b.add_argument("--stop", type=int, required=True)
    b.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    if a.cmd == "plan":
        catalog(
            a.index,
            a.out,
            {r["identity"] for p in a.exclude for r in lines(p)},
            a.count,
        )
        return
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for path in pool.map(
            build_pack, ((a.catalog, a.out, i) for i in range(a.start, a.stop))
        ):
            print(path.name, flush=True)


if __name__ == "__main__":
    main()

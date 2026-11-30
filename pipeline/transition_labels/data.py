"""Index, sample and materialize exact +30 retained-step DROID endpoint pairs on CPU."""

import argparse
import bisect
import hashlib
import itertools
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pipeline.dense_description.imaging import DEFAULT_ROTATE_180_CAMERAS, process_image

from .common import atomic, digest, lines, save, save_lines
from .records import checked_bucket, local_path, next_record, reader

SOURCES = ("success", "failure", "roboarena")
SHOULDERS = ("shoulder_image_1", "shoulder_image_2")
VEL = "action/cartesian_velocity"
HORIZON = 30
SLOTS = ("current_shoulder", "current_wrist", "future_shoulder", "future_wrist")
SUPPORT = (
    (
        "success/success-00287.tfrecord",
        0,
        73,
        "shoulder_image_1",
        "97511c3d9d4b76e06f2dc657",
    ),
    (
        "failure/failure-00017.tfrecord",
        1,
        69,
        "shoulder_image_1",
        "be66b8fee4668b9ade66e52c",
    ),
)


def support_plan(rows):
    """Resolve the two hand-annotated exemplars in a regional or campus index."""
    result = {}
    for r in rows:
        path = r.get("origin", r["ref"]["uri"])
        for suffix, idx, anchor, cam, key in SUPPORT:
            if path.endswith(suffix) and r["record_index"] == idx:
                if (
                    digest([r["identity"], anchor, cam, HORIZON, r["keep_hash"]])[:24]
                    != key
                ):
                    raise ValueError(
                        "Support trajectory revision or stop filter changed"
                    )
                result[key] = dict(**r, anchor=anchor, shoulder=cam, id=key)
    if len(result) != 2:
        raise ValueError("Index must contain both named support episodes")
    return [result[x[-1]] for x in SUPPORT]


def retained(source, n, velocity=None):
    if source not in SOURCES:
        raise ValueError(source)
    if source == "roboarena":
        return np.arange(n)
    v = np.asarray(velocity)
    if (
        v.ndim != 2
        or v.shape[0] != n
        or v.shape[1] < 3
        or not np.isfinite(v[:, :3]).all()
    ):
        raise ValueError(
            f"Missing or misaligned commanded Cartesian velocity for {source} ({n} frames)"
        )
    return np.flatnonzero(np.sum(v[:, :3] ** 2, axis=1) > 0.001)


def meta(source, lens, identity, org, velocity):
    if not identity:
        raise ValueError("No canonical episode identity")
    n = lens.get("wrist_image", 0)
    cams = [k for k in SHOULDERS if n and lens.get(k, 0) == n]
    if not cams:
        return None
    keep = retained(source, n, velocity)
    if len(keep) <= HORIZON:
        return None
    return dict(
        source=source,
        identity=identity,
        org=org,
        cameras=cams,
        n=n,
        eligible=len(keep) - HORIZON,
        keep_hash=hashlib.sha256(keep.astype("<i8").tobytes()).hexdigest(),
    )


def decode(buf, source):
    import tensorflow as tf
    from tensorflow.core.framework.tensor_pb2 import TensorProto

    f = tf.train.Example.FromString(buf).features.feature

    def text(k):
        return (
            f[k].bytes_list.value[0].decode()
            if k in f and f[k].bytes_list.value
            else ""
        )

    lens = {
        k: len(f[k].bytes_list.value) for k in (*SHOULDERS, "wrist_image") if k in f
    }
    v = None
    if source != "roboarena" and VEL in f and f[VEL].bytes_list.value:
        v = tf.make_ndarray(TensorProto.FromString(f[VEL].bytes_list.value[0]))
    m = meta(source, lens, text("rel_path") or text("episode_id"), text("org"), v)
    return f, m, retained(source, m["n"], v) if m else None


def shard_index(ref, root):
    if ref["source"] not in SOURCES:
        raise ValueError(ref["source"])
    ref = {k: ref[k] for k in ("source", "uri", "generation") if k in ref}
    if not ref["uri"].startswith("gs://"):
        path = local_path(ref["uri"])
        ref.update(
            uri=str(path), revision=[path.stat().st_size, path.stat().st_mtime_ns]
        )
    dest = root / (digest([1, ref]) + ".jsonl")
    if dest.exists():
        return dest
    rows = []
    with reader(ref) as f:
        offset = 0
        for i in itertools.count():
            buf = next_record(f)
            if buf is None:
                break
            _, m, _keep = decode(buf, ref["source"])
            if m:
                rows.append(dict(**m, ref=ref, offset=offset, record_index=i))
            offset += 16 + len(buf)
            del buf, _, _keep
    save_lines(dest, rows)
    return dest


def discover(bucket, prefix):
    regional = checked_bucket(bucket)
    refs = []
    for source in SOURCES:
        p = f"{prefix.strip('/')}/{source}/"
        matches = sorted(
            (
                b
                for b in regional.list_blobs(
                    prefix=p, fields="items(name,generation),nextPageToken"
                )
                if b.name.endswith(".tfrecord")
            ),
            key=lambda b: b.name,
        )
        if not matches:
            raise ValueError("No .tfrecord shards for " + p)
        refs.extend(
            {
                "source": source,
                "uri": f"gs://{bucket}/{b.name}",
                "generation": str(b.generation),
            }
            for b in matches
        )
    return refs


def audit_index(folder):
    """Adapter for already-local audited serialized Examples. Never opens the origin URI."""
    for r in json.loads((folder / "audit.json").read_text())["records"]:
        f = r["fields"]
        lens = {k: f[k]["length"] for k in (*SHOULDERS, "wrist_image") if k in f}
        s = r["source"]
        with np.load(folder / (r["stem"] + ".npz")) as z:
            m = meta(
                s,
                lens,
                (
                    f.get("rel_path", {}).get("text")
                    or f.get("episode_id", {}).get("text")
                ),
                f.get("org", {}).get("text", ""),
                z[VEL] if s != "roboarena" and VEL in z else None,
            )
        if m:
            yield dict(
                **m,
                ref={
                    "uri": str((folder / (r["stem"] + ".record")).resolve()),
                    "single": True,
                },
                record_index=r["record_index"],
                origin=r["file"]["name"],
                generation=r["file"]["generation"],
            )


def choose(rows, count, seed, mix, exclude=()):
    if count < 1 or mix not in ("balanced", "trajectory", "window"):
        raise ValueError("Expected positive count and a known sampling mode")
    seen = set(exclude)
    unique = {}
    for r in rows:
        key = r["identity"]
        if key in seen:
            continue
        if key in unique:
            if (
                unique[key]["source"] != r["source"]
                or unique[key]["keep_hash"] != r["keep_hash"]
            ):
                raise ValueError("Conflicting copies of " + key)
            continue
        unique[key] = r
    rows = [unique[k] for k in sorted(unique)]
    rng = random.Random(seed)
    picks = []

    def round_robin(group, n):
        # Each trajectory gets one distinct window per round before it is revisited.
        uses = defaultdict(int)
        group = list(group)
        next_pos = defaultdict(dict)
        while n:
            if not group:
                raise ValueError(
                    "Requested more unique windows than available in a sampling group"
                )
            rng.shuffle(group)
            remaining = []
            for r in group:
                key = r["identity"]
                available = r["eligible"] - uses[key]
                draw = rng.randrange(available)
                swap = next_pos[key]
                anchor = swap.get(draw, draw)
                swap[draw] = swap.get(available - 1, available - 1)
                uses[key] += 1
                picks.append((r, anchor))
                n -= 1
                if not n:
                    return
                if available > 1:
                    remaining.append(r)
            group = remaining

    if mix == "balanced":
        offset = seed % len(SOURCES)
        for j in range(len(SOURCES)):
            n = count // 3 + int(j < count % 3)
            round_robin(
                [r for r in rows if r["source"] == SOURCES[(offset + j) % 3]], n
            )
    elif mix == "trajectory":
        round_robin(rows, count)
    else:
        ends = list(itertools.accumulate(r["eligible"] for r in rows))
        if not ends or count > ends[-1]:
            raise ValueError("Not enough windows")
        for v in rng.sample(range(ends[-1]), count):
            i = bisect.bisect_right(ends, v)
            picks.append((rows[i], v - (ends[i - 1] if i else 0)))
    out = []
    for r, a in picks:
        k = digest([seed, r["identity"], a, "shoulder"])
        cam = random.Random(k).choice(r["cameras"])
        out.append(
            dict(
                **r,
                anchor=a,
                shoulder=cam,
                id=digest([r["identity"], a, cam, HORIZON, r["keep_hash"]])[:24],
            )
        )
    return out


def extract_group(group, root):
    first = group[0]
    ref = first["ref"]
    results = []
    if "revision" in ref:
        stat = Path(ref["uri"]).stat()
        if [stat.st_size, stat.st_mtime_ns] != ref["revision"]:
            raise ValueError("Local shard changed since indexing")
    with reader(ref) as stream:
        for _, items in itertools.groupby(
            sorted(group, key=lambda r: r["record_index"]),
            key=lambda r: r["record_index"],
        ):
            items = list(items)
            r = items[0]
            if ref.get("single"):
                buf = stream.read()
            else:
                stream.seek(r["offset"])
                buf = next_record(stream)
            f, m, keep = decode(buf, r["source"])
            if not m or (m["identity"], m["keep_hash"]) != (
                r["identity"],
                r["keep_hash"],
            ):
                raise ValueError("Episode content or stop-filter indices changed")
            for row in items:
                a = row["anchor"]
                start, end = int(keep[a]), int(keep[a + HORIZON])
                cams = [row["shoulder"], "wrist_image"] * 2
                images = {}
                for slot, cam, t in zip(
                    SLOTS, cams, [start, start, end, end], strict=True
                ):
                    raw = f[cam].bytes_list.value[t]
                    if not raw:
                        raise ValueError("Empty camera image")
                    jpg = process_image(raw, cam, DEFAULT_ROTATE_180_CAMERAS, 1.5)
                    p = Path("media") / row["id"] / (slot + ".jpg")
                    atomic(root / p, jpg)
                    images[slot] = {
                        "path": p.as_posix(),
                        "sha256": hashlib.sha256(jpg).hexdigest(),
                    }
                out = {
                    k: row[k]
                    for k in (
                        "id",
                        "identity",
                        "org",
                        "source",
                        "shoulder",
                        "anchor",
                        "eligible",
                        "record_index",
                    )
                }
                out.update(
                    origin=row.get("origin", ref["uri"]),
                    generation=row.get("generation", ref.get("generation")),
                    start_native=start,
                    end_native=end,
                    stopped_between=end - start - HORIZON,
                    horizon_retained=HORIZON,
                    images=images,
                )
                results.append(out)
            del f, buf
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list-shards")
    ls.add_argument("--bucket", required=True)
    ls.add_argument("--prefix", default="datasets/droid")
    ls.add_argument("--out", type=Path, required=True)
    i = sub.add_parser("index")
    g = i.add_mutually_exclusive_group(required=True)
    g.add_argument("--shards", type=Path)
    g.add_argument("--audit", type=Path)
    i.add_argument("--out", type=Path, required=True)
    i.add_argument("--workers", type=int, default=2)
    s = sub.add_parser("sample")
    s.add_argument("--index", type=Path, required=True)
    s.add_argument("--exclude", type=Path, action="append", default=[])
    s.add_argument("--count", type=int, required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--mix", choices=["balanced", "trajectory", "window"], required=True)
    s.add_argument("--out", type=Path, required=True)
    ex = sub.add_parser("support-plan")
    ex.add_argument("--index", type=Path, required=True)
    ex.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("extract")
    e.add_argument("--plan", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.cmd == "list-shards":
        save(a.out, discover(a.bucket, a.prefix))
    elif a.cmd == "index":
        if a.audit:
            save_lines(a.out, audit_index(a.audit))
            return
        refs = json.loads(a.shards.read_text())
        refs = refs["files"] if isinstance(refs, dict) else refs
        cache = a.out.parent / (a.out.name + ".parts")
        cache.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(a.workers) as pool:
            part = list(pool.map(lambda r: shard_index(r, cache), refs))
        save_lines(a.out, itertools.chain.from_iterable(lines(f) for f in part))
    elif a.cmd == "support-plan":
        save_lines(a.out, support_plan(lines(a.index)))
    elif a.cmd == "sample":
        excluded = {r["identity"] for p in a.exclude for r in lines(p)}
        save_lines(a.out, choose(lines(a.index), a.count, a.seed, a.mix, excluded))
    else:
        rows = list(lines(a.plan))
        groups = defaultdict(list)
        for r in rows:
            groups[r["ref"]["uri"]].append(r)
        if not rows or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Empty or duplicate plan")
        with ThreadPoolExecutor(a.workers) as pool:
            byid = {
                r["id"]: r
                for part in pool.map(lambda g: extract_group(g, a.out), groups.values())
                for r in part
            }
        save_lines(a.out / "samples.jsonl", (byid[r["id"]] for r in rows))


if __name__ == "__main__":
    main()

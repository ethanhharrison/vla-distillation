"""Same-region, generation-pinned loader; only download the local worker's lanes."""

import bisect
import hashlib
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from pipeline.transition_labels.records import checked_bucket
from .dataset import BATCH, Order
from .example import HEIGHT, WIDTH, Tokens, pixels


def cached(ref, cache):
    u = urlsplit(ref["uri"])
    if u.scheme != "gs" or not ref["sha256"] or int(ref["generation"]) <= 0:
        raise ValueError("Unpinned GCS object")
    bucket = checked_bucket(u.netloc)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / ref["sha256"]
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as f:
            tmp = Path(f.name)
        try:
            gen = int(ref["generation"])
            bucket.blob(u.path[1:], generation=gen).download_to_filename(
                tmp, if_generation_match=gen, checksum="crc32c"
            )
            with tmp.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != ref["sha256"]:
                    raise ValueError("Regional shard hash mismatch")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return path


class Batches:
    def __init__(self, manifest, tokenizer, cache, mesh, sharding, fold, seq_len):
        import jax
        import pyarrow.parquet as pq

        self.tokenizer = Tokens(tokenizer)
        self.fold = fold
        self.seq_len = seq_len
        self.sharding = sharding
        idx = sharding.addressable_devices_indices_map((BATCH, 1))
        self.lanes = sorted(
            {k for s in idx.values() for k in range(*s[0].indices(BATCH))}
        )
        if not self.lanes:
            raise ValueError("No local data lanes")
        files = manifest["files"][fold]
        boundaries = np.r_[0, np.cumsum([f["n"] for f in files])].tolist()
        self.order = Order(boundaries[-1])
        self.n_eval = (self.order.n + BATCH - 1) // BATCH
        # Validation is row-major and small. Assign contiguous lanes just as in
        # training, so the full held-out set is read once (including a partial batch).
        self.rows = {}
        self.pos = 0
        want = {}
        for lane in self.lanes:
            if fold == "train":
                lo, hi = map(int, self.order.offsets[lane : lane + 2])
            else:
                lo = lane * (self.order.n // BATCH) + min(lane, self.order.n % BATCH)
                hi = lo + self.order.n // BATCH + (lane < self.order.n % BATCH)
            self.rows[lane] = [None] * (hi - lo)
            start = lo
            while start < hi:
                j = bisect.bisect_right(boundaries, start) - 1
                end = min(hi, boundaries[j + 1])
                want.setdefault(j, []).append(
                    (lane, start - lo, start - boundaries[j], end - start)
                )
                start = end

        def load(j):
            table = pq.read_table(cached(files[j], cache))
            if table.num_rows != files[j]["n"]:
                raise ValueError("Manifest row count mismatch")
            for lane, offset, first, n in want[j]:
                rows = table.slice(first, n).to_pylist()
                if any(x["fold"] != fold for x in rows):
                    raise ValueError("Split leakage")
                self.rows[lane][offset : offset + n] = [
                    (r, self.tokenizer.target_ids(r["answer"])) for r in rows
                ]

        with ThreadPoolExecutor(6) as pool:
            list(pool.map(load, want))
        self.perms = {}
        self.pool = ThreadPoolExecutor(max_workers=min(8, len(self.lanes)))
        self.prefetch = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.dummy = self.tokenizer.make([self.tokenizer.t.eos_token_id], self.seq_len)
        self.dummy["targets_segmentation"][:] = 0
        self.dummy["images"] = np.zeros((4, HEIGHT, WIDTH, 3), np.uint8)
        print(
            f"Host {jax.process_index()} owns {len(self.lanes)} {fold} lanes, {sum(map(len, self.rows.values()))} rows",
            flush=True,
        )

    def reset(self):
        self.seek(0)

    def seek(self, step):
        if self.future is not None:
            self.future.result()
            self.future = None
        self.pos = step

    def __iter__(self):
        return self

    def host_batch(self, step):
        def sample(lane):
            if self.fold == "train":
                epoch = step // (2 * self.order.half_steps)
                k = (lane, epoch)
                if k not in self.perms:
                    self.perms[k] = self.order.epoch(lane, epoch)
                pos = self.order.entry(lane, step, self.perms[k])
            else:
                pos = step if step < len(self.rows[lane]) else None
            if pos is None:
                return self.dummy
            r, t = self.rows[lane][pos]
            return {**self.tokenizer.make(t, self.seq_len), "images": pixels(r)}

        records = list(self.pool.map(sample, self.lanes))
        return {k: np.stack([r[k] for r in records]) for k in records[0]}

    def __next__(self):
        limit = 4 * self.order.half_steps if self.fold == "train" else self.n_eval
        if self.pos >= limit:
            raise StopIteration
        arrays = (
            self.future.result()
            if self.future is not None
            else self.host_batch(self.pos)
        )
        self.pos += 1
        self.future = (
            self.prefetch.submit(self.host_batch, self.pos)
            if self.pos < limit
            else None
        )
        return self.distribute(arrays)

    def distribute(self, arrays):
        import jax

        mapping = {k: i for i, k in enumerate(self.lanes)}

        def device_array(a):
            def callback(idx):
                if any(
                    s.indices(n) != (0, n, 1)
                    for s, n in zip(idx[1:], a.shape[1:], strict=True)
                ):
                    raise ValueError("Input sharding must not slice time/pixels")
                return a[[mapping[i] for i in range(*idx[0].indices(BATCH))]]

            return jax.make_array_from_callback(
                (BATCH, *a.shape[1:]), self.sharding, callback
            )

        return {k: device_array(a) for k, a in arrays.items()}

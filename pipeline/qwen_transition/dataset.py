"""Immutable regional dataset manifest; two permutations, four equal-duration blocks."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from pipeline.transition_labels.budget import Ledger
from pipeline.transition_labels.funding import budget_exhausted
from pipeline.transition_labels.common import digest, lines, save
from .example import REVISION, Tokens, canonical

BATCH = 256
SEED = 20261130


class Order:
    """A batch draws one example from each of 256 disjoint, shuffled pools.

    A pool is a contiguous part of a keyed permutation of whole Parquet files.
    This spreads physical reads across workers. Rows inside each pool are
    shuffled uniformly without replacement every epoch, not read in file order.
    """

    def __init__(self, n, batch=BATCH):
        if n < 1 or batch < 1:
            raise ValueError("Empty split")
        self.n, self.batch = n, batch
        half = (n + 1) // 2
        self.half_steps = math.ceil(half / batch)
        self.first = np.array(
            [half // batch + (i < half % batch) for i in range(batch)]
        )
        n2 = n - half
        self.second = np.array([n2 // batch + (i < n2 % batch) for i in range(batch)])
        self.offsets = np.r_[0, np.cumsum(self.first + self.second)]
        assert self.offsets[-1] == n

    def epoch(self, lane, epoch):
        if not 0 <= lane < self.batch or epoch not in (0, 1):
            raise ValueError("Invalid epoch/lane")
        rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([SEED, lane, epoch, self.n]))
        )
        return rng.permutation(self.offsets[lane + 1] - self.offsets[lane])

    def entry(self, lane, step, perm):
        if not 0 <= step < 4 * self.half_steps:
            raise IndexError(step)
        block, offset = divmod(step, self.half_steps)
        pos = offset + (int(self.first[lane]) if block % 2 else 0)
        valid = int(self.second[lane] if block % 2 else self.first[lane])
        return int(perm[pos]) if offset < valid else None


def freeze(root, tok_path, qualify=False):
    from transformers import AutoTokenizer
    from pipeline.transition_labels.archive import BUCKET

    ledger = Ledger(root / "budget.sqlite")
    active, total = ledger.db.execute(
        "SELECT count(*)-count(settled),coalesce(sum(valid),0) FROM jobs"
    ).fetchone()
    if not qualify and (active or not budget_exhausted(root, ledger)):
        raise ValueError(
            "Production manifest cannot be frozen before the campaign is finished"
        )
    tok = Tokens(AutoTokenizer.from_pretrained(tok_path, local_files_only=True))
    files = {"train": [], "val": []}
    sids = set()
    episodes = {}
    counts = Counter()
    longest = 0
    protocols = set()
    for fp in sorted((root / "labels").glob("*/archive.json")):
        pack = json.loads(fp.read_text())
        protocols.add(pack["protocol"])
        rows = list(lines(fp.parent / "labels.jsonl"))
        if len(rows) != pack["valid"]:
            raise ValueError("Mismatched archive/labels")
        lengths = (
            tok.t(
                [canonical(r["label"]) for r in rows],
                add_special_tokens=False,
                return_length=True,
            )["length"]
            if rows
            else []
        )
        for r, length in zip(rows, lengths, strict=True):
            k = r["provenance"]["identity"]
            f = r["fold"]
            if r["id"] in sids or episodes.setdefault(k, f) != f:
                raise ValueError("Duplicate or leaked trajectory")
            sids.add(r["id"])
            counts[(f, r["source"])] += 1
            longest = max(
                longest, len(tok.prefix) + length
            )  # includes EOS, minus causal shift.
        for f in files:
            if f in pack:
                entry = pack[f]
                if not entry["uri"].startswith("gs://" + BUCKET + "/") or entry[
                    "n"
                ] != sum(r["fold"] == f for r in rows):
                    raise ValueError("Regional archive or row count mismatch")
                files[f].append(entry)
    if (
        len(protocols) != 1
        or (not qualify and total != len(sids))
        or not all(files.values())
    ):
        raise ValueError("Unarchived rows, mixed protocol or empty fold")
    for f in files:
        files[f].sort(key=lambda r: digest([SEED, f, r["sha256"]]))
    n = sum(r["n"] for r in files["train"])
    schedule = Order(n)
    manifest = dict(
        version=1,
        qualification_only=qualify,
        hf_revision=REVISION,
        protocol=protocols.pop(),
        batch=BATCH,
        seed=SEED,
        files=files,
        counts={
            f: {s: counts[f, s] for s in ("success", "failure", "roboarena")}
            for f in files
        },
        trajectories={f: sum(v == f for v in episodes.values()) for f in files},
        windows=len(sids),
        max_actual_tokens=longest,
        seq_len=math.ceil(longest / 128) * 128,
        prefix_tokens=len(tok.prefix),
        half_steps=schedule.half_steps,
        steps=4 * schedule.half_steps,
        source_catalog_sha256=hashlib.sha256(
            (root / "catalog.json").read_bytes()
        ).hexdigest(),
    )
    dest = root / "manifests" / (digest(manifest) + ".json")
    save(dest, manifest)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--qualification", action="store_true")
    a = p.parse_args()
    print(freeze(a.root, a.tokenizer, a.qualification))

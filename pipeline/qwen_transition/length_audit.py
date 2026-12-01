"""Count real and supervised student tokens from immutable, archived teacher answers."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from pipeline.transition_labels.common import lines, save
from .dataset import BATCH, Order
from .example import Tokens, canonical


def from_histogram(hist, prefix):
    n = sum(hist.values())
    if not n or prefix < 1:
        raise ValueError("Need a nonempty fold and a real prefix")
    causal = sum(k * v for k, v in hist.items())
    # Inputs omit the final EOS, but its prediction contributes to CE.
    supervised = causal - (prefix - 1) * n
    quantiles = {}
    for name, p in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100)):
        index = (n * p + 99) // 100
        seen = 0
        for k, v in sorted(hist.items()):
            seen += v
            if seen >= index:
                quantiles[name] = k
                break
    return dict(
        rows=n,
        input_tokens=causal,
        supervised_tokens=supervised,
        lengths=quantiles,
        beyond_1024=sum(v for k, v in hist.items() if k > 1024),
    )


def audit(root, tokenizer):
    # Freeze membership at the beginning; each archive.json is published atomically,
    # after the result and label files are immutable.
    paths = sorted((root / "labels").glob("*/archive.json"))
    digest = hashlib.sha256()
    hist = {f: Counter() for f in ("train", "val")}
    maxima = {}
    prompt = Tokens(tokenizer)
    reserved = tuple(tokenizer.all_special_tokens)
    for file in paths:
        raw = file.read_bytes()
        digest.update(file.parent.name.encode() + b":" + hashlib.sha256(raw).digest())
        pack = json.loads(raw)
        rows = list(lines(file.parent / "labels.jsonl"))
        if pack["valid"] != len(rows):
            raise ValueError(f"Archive/label count mismatch: {file.parent.name}")
        if not rows:
            continue
        answers = [canonical(r["label"]) for r in rows]
        if any(special in answer for answer in answers for special in reserved):
            raise ValueError(f"Reserved control token in pack {file.parent.name}")
        lengths = tokenizer(answers, add_special_tokens=False, return_length=True)[
            "length"
        ]
        for row, k in zip(rows, lengths, strict=True):
            length = len(prompt.prefix) + k
            fold = row["fold"]
            hist[fold][length] += 1
            if length > maxima.get(fold, {}).get("length", 0):
                maxima[fold] = dict(length=length, pack=file.parent.name, id=row["id"])
    counts = {fold: from_histogram(h, len(prompt.prefix)) for fold, h in hist.items()}
    length = math.ceil(max(m["length"] for m in maxima.values()) / 128) * 128
    steps = 4 * Order(counts["train"]["rows"]).half_steps
    return dict(
        qualification_only=True,
        archive_snapshot_sha256=digest.hexdigest(),
        archived_packs=len(paths),
        prefix_tokens=len(prompt.prefix),
        counts=counts,
        longest=maxima,
        padded_length=length,
        two_epoch_steps=steps,
        two_epoch_padded_input_slots=steps * BATCH * length,
        two_epoch_real_train_input_tokens=2 * counts["train"]["input_tokens"],
        two_epoch_supervised_tokens=2 * counts["train"]["supervised_tokens"],
    )


def main():
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--tokenizer", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    report = audit(
        args.root, AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    )
    save(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

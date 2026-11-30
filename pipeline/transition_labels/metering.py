"""Reconcile per-request 429s against the independent provider-wide Batch token totals."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from .budget import Ledger, upper
from .common import digest, lines, save


def unused(response_rows, mapping, job):
    ni = no = success = rejected = credit = 0
    seen = set()
    for r in response_rows:
        rid = r["custom_id"]
        if rid not in mapping or rid in seen:
            raise ValueError("Unexpected or duplicate custom ID in accounting evidence")
        seen.add(rid)
        resp = r.get("response") or {}
        body = resp.get("body") or {}
        if not isinstance(body, dict):
            return None
        usage = body.get("usage")
        if (
            resp.get("status_code") == 200
            and usage
            and body.get("status") == "completed"
        ):
            ni += usage["input_tokens"]
            no += usage["output_tokens"]
            success += 1
        elif (
            resp.get("status_code") == 429
            and not usage
            and (body.get("error") or {}).get("code") == "rate_limit_exceeded"
        ):
            rejected += 1
            credit += upper(mapping[rid])
        else:
            return None
    if not credit:
        return None
    totals = job.get("usage") or {}
    counts = job.get("request_counts") or {}
    if (
        job.get("status") != "completed"
        or len(mapping) != len(seen)
        or (success, rejected, len(seen))
        != tuple(counts.get(k) for k in ("completed", "failed", "total"))
        or (ni, no, ni + no)
        != tuple(
            totals.get(k) for k in ("input_tokens", "output_tokens", "total_tokens")
        )
    ):
        return None
    return dict(
        job=job["id"],
        completed=success,
        rejected=rejected,
        input_tokens=ni,
        output_tokens=no,
        released_nano=credit,
    )


def reconcile(root, n, db):
    at = root / "labels" / f"{n:06d}"
    receipt = json.loads((at / "receipt.json").read_text())
    if (
        receipt["count"] == receipt["valid"]
        or receipt["job"].get("transport") == "flex"
    ):
        return
    spool = root / "spool" / at.name
    p = spool / "requests.map"
    cm = json.loads((spool / "manifest.json").read_text())
    if (
        cm["sha256"] != receipt["input_sha"]
        or hashlib.sha256(p.read_bytes()).hexdigest() != cm["map_sha256"]
    ):
        raise ValueError("Metering manifest mismatch")
    mapping = {x["custom_id"]: x["input_bound"] for x in lines(p)}
    with gzip.open(at / "responses.jsonl.gz", "rt") as f:
        proof = unused(map(json.loads, f), mapping, receipt["job"])
    if proof:
        proof.update(request_sha=cm["sha256"], map_sha=cm["map_sha256"])
        save(at / "metering.json", proof)
        db.release_proven(
            n,
            cm["sha256"],
            receipt["accounted_nano"],
            proof["released_nano"],
            digest(proof),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    db = Ledger(a.root / "budget.sqlite")
    for (n,) in db.db.execute(
        "SELECT num FROM jobs WHERE settled IS NOT NULL AND valid<total ORDER BY num"
    ).fetchall():
        reconcile(a.root, n, db)
    print(
        "Proven unused nanodollars:",
        db.db.execute(
            "SELECT coalesce(sum(released),0) FROM release_proofs"
        ).fetchone()[0],
    )

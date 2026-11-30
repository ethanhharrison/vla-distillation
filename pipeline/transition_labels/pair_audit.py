"""Verify raw response identities, eligibility for retry and paired-study accounting."""

import argparse
import json
import sqlite3
from pathlib import Path

from .budget import charge
from .common import digest, save
from .pair_study import NAME
from .pair_wire import assess, summarize, verified_plan


def verify(root):
    out = root / "studies" / NAME
    plan = verified_plan(out)
    final = json.loads((out / "settled.json").read_text())
    recounted = summarize(out, plan)
    if any(final[k] != v for k, v in recounted.items()):
        raise ValueError("Settled report and raw attempts disagree")
    fresh = {
        m["response_id"]
        for pair in json.loads((out / "cases.json").read_text())
        for m in pair
    }
    counts = {
        arm: dict(
            first_requests=0,
            first_valid_requests=0,
            capacity_429=0,
            accepted_requests=0,
            wire_attempts=0,
            inputs=0,
            outputs=0,
            reasoning=0,
            nano=0,
            unknown=0,
        )
        for arm in ("single", "pair")
    }
    metric_rows = []
    for row in plan["requests"]:
        kind = "pair" if len(row["ids"]) == 2 else "single"
        col = counts[kind]
        prev = None
        paths = sorted((out / "attempts" / row["key"]).glob("*.json"))
        if paths:
            col["first_requests"] += 1
        for i, f in enumerate(paths, 1):
            a = json.loads(f.read_text())
            if (
                f.stem != f"{i:02d}"
                or a["sha"] != row["sha"]
                or (
                    prev is not None
                    and (not prev.get("unavailable") or a["sent"] < prev["retry_at"])
                )
            ):
                raise ValueError(
                    "Incorrect identity, repeat paid attempt, or early retry"
                )
            col["wire_attempts"] += 1
            prev = a
            if a["state"] == "intent":
                col["unknown"] += 1
                if i != len(paths):
                    raise ValueError("Attempt after unknown result")
                continue
            e = a["evidence"]
            resp = e["response"]
            b = resp["body"]
            if (e["custom_id"], e["attempts"]) != ("dt-pair-study-" + row["key"], i):
                raise ValueError("Misdirected wire receipt")
            verified = assess(row, e, a["elapsed"])
            if any(a[k] != v for k, v in verified.items()):
                raise ValueError("Charge or label disagrees with its wire receipt")
            if a["unavailable"]:
                col["capacity_429"] += 1
            if a["labels"]:
                rid = b.get("id")
                if (
                    not isinstance(rid, str)
                    or not rid.startswith("resp_")
                    or rid in fresh
                    or not resp.get("request_id")
                ):
                    raise ValueError(
                        "Missing, duplicated or previously archived response identity"
                    )
                fresh.add(rid)
                u = b["usage"]
                if charge(u, row["input_bound"], row["output_cap"]) != a["nano"]:
                    raise ValueError("Bill does not match priced usage")
                col["accepted_requests"] += 1
                col["first_valid_requests"] += i == 1
                col["inputs"] += u["input_tokens"]
                col["outputs"] += u["output_tokens"]
                col["reasoning"] += (u.get("output_tokens_details") or {}).get(
                    "reasoning_tokens", 0
                )
            col["nano"] += a["nano"]
        metric_rows.append(
            dict(
                pair_id=int(row["key"][:2]),
                kind=kind,
                attempts=len(paths),
                valid=sum(s in final["labels"][kind] for s in row["ids"]),
            )
        )
    with sqlite3.connect(f"file:{root}/budget.sqlite?mode=ro", uri=True) as db:
        ledger = db.execute(
            "SELECT sha,reserved,settled FROM studies WHERE name=?", (NAME,)
        ).fetchone()
    if ledger != (digest(plan), plan["reserved_nano"], final["nano"]):
        raise ValueError("Shared budget not reconciled to the study")
    if (
        not any(c["unknown"] for c in counts.values())
        and sum(c["nano"] for c in counts.values()) != final["nano"]
    ):
        raise ValueError("Paid receipts do not add up")
    return dict(
        name=NAME,
        plan_sha=digest(plan),
        receipt_arms=counts,
        nano=final["nano"],
        requests=metric_rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    audit = verify(a.root)
    save(a.root / "studies" / NAME / "verified.json", audit)
    print(json.dumps(audit["receipt_arms"]))

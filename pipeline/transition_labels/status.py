"""Read-only report of accepted samples and metered/maximum outstanding teacher spend."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from .common import lines, save


def report(root):
    db = sqlite3.connect(f"file:{root / 'budget.sqlite'}?mode=ro", uri=True)
    db.execute("BEGIN")
    jobs, total, valid, closed, holds = db.execute(
        "SELECT count(*),coalesce(sum(total),0),coalesce(sum(valid),0),coalesce(sum(settled),0),coalesce(sum(case when settled is null then reserved else 0 end),0) FROM jobs"
    ).fetchone()
    refund = db.execute(
        "SELECT coalesce(sum(released),0) FROM release_proofs"
    ).fetchone()[0]
    study_paid = study_open = 0
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='studies'").fetchone():
        study_paid, study_open = db.execute(
            "SELECT coalesce(sum(settled),0),coalesce(sum(CASE WHEN settled IS NULL THEN reserved ELSE 0 END),0) FROM studies"
        ).fetchone()
    has_routes = db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='flex_routes' AND type='table'"
    ).fetchone()
    flex = (
        db.execute("SELECT count(*) FROM flex_routes").fetchone()[0]
        if has_routes
        else 0
    )
    # Take only the receipt set represented in this particular ledger snapshot.
    complete = db.execute(
        "SELECT num,valid FROM jobs WHERE settled IS NOT NULL ORDER BY num"
    ).fetchall()
    db.close()
    src = defaultdict(Counter)
    ep = defaultdict(set)
    lab = defaultdict(set)
    shard = defaultdict(set)
    anchors = defaultdict(Counter)
    classes = {}
    archived = 0
    for n, count in complete:
        p = root / "labels" / f"{n:06d}"
        observed = 0
        for row in lines(p / "labels.jsonl"):
            src[row["source"]][row["fold"]] += 1
            prov = row["provenance"]
            key = prov["identity"]
            source = row["source"]
            if classes.setdefault(key, row["fold"]) != row["fold"]:
                raise ValueError("Trajectory crossed split")
            ep[source].add(key)
            lab[source].add(prov["org"])
            shard[source].add(prov["origin"])
            anchors[source][
                min(3, 4 * prov["retained_start"] // max(1, prov["eligible"]))
            ] += 1
            observed += 1
        if observed != count:
            raise ValueError(f"Receipt/annotation mismatch in {n}")
        if (p / "archive.json").exists():
            archived += count
    return dict(
        funded_packs=jobs,
        batch_files=jobs - flex,
        flex_packs=flex,
        requested_or_reserved=total,
        valid_labels=valid,
        cloud_verified_labels=archived,
        study_only_usd={"settled": study_paid / 1e9, "open": study_open / 1e9},
        metered_or_conservatively_charged_usd=(closed - refund + study_paid) / 1e9,
        open_reservation_usd=(holds + study_open) / 1e9,
        maximum_cost_with_outstanding_usd=(
            closed - refund + holds + study_paid + study_open
        )
        / 1e9,
        per_source={
            s: dict(
                folds=dict(src[s]),
                distinct_trajectories=len(ep[s]),
                distinct_orgs=len(lab[s]),
                distinct_tfrecords=len(shard[s]),
                anchor_quartiles=[anchors[s][q] for q in range(4)],
            )
            for s in sorted(src)
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    r = report(a.root)
    if a.json:
        save(a.json, r)
    print(json.dumps(r, indent=2))

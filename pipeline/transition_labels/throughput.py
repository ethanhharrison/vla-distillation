"""Observe delivered labels, not upload speed; no OpenAI credentials or calls."""

import argparse
import json
import shutil
import sqlite3
import time
from pathlib import Path

from .batch import lock


def snapshot(root):
    def ro(path):
        return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)

    db = ro(root / "budget.sqlite")
    try:
        db.execute("BEGIN")
        ba, bo = (
            db.execute("""SELECT sum(coalesce(valid,complete,0)),count(*)-count(settled)
        FROM jobs LEFT JOIN progress USING(num) WHERE num NOT IN(SELECT num FROM flex_routes)""").fetchone()
        )
        done, paid, bound = (
            db.execute("""SELECT sum(valid),sum(settled)-(SELECT coalesce(sum(released),0) FROM release_proofs),
        sum(coalesce(settled,reserved))-(SELECT coalesce(sum(released),0) FROM release_proofs) FROM jobs""").fetchone()
        )
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='studies'").fetchone():
            extra, held = db.execute(
                "SELECT coalesce(sum(settled),0),coalesce(sum(coalesce(settled,reserved)),0) FROM studies"
            ).fetchone()
            paid += extra
            bound += held
        fgood = db.execute(
            "SELECT coalesce(sum(valid),0) FROM jobs JOIN flex_routes USING(num)"
        ).fetchone()[0]
        open_flex = [
            n
            for (n,) in db.execute(
                "SELECT num FROM jobs JOIN flex_routes USING(num) WHERE settled IS NULL"
            )
        ]
    finally:
        db.close()
    partial = 0
    for n in open_flex:
        f = root / "spool" / f"{n:06d}" / "flex-attempts.sqlite"
        if f.is_file():
            d = ro(f)
            try:
                if d.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='items'"
                ).fetchone():
                    partial += d.execute("""SELECT count(*) FROM items WHERE state='done' AND
                    json_extract(evidence,'$.response.body.service_tier')='flex' AND
                    json_extract(evidence,'$.response.body.status')='completed'""").fetchone()[
                        0
                    ]
            finally:
                d.close()
    h = root / "flex" / "heartbeat.json"
    h = json.loads(h.read_text()) if h.is_file() else {}
    return dict(
        at=time.time(),
        batch_completed=ba,
        flex_completed=fgood + partial,
        settled_labels=done,
        bound_usd=bound / 1e9,
        settled_usd=paid / 1e9,
        open_batch=bo,
        open_direct=len(open_flex),
        direct_width=h.get("width"),
        direct_inflight=h.get("inflight"),
        direct_headroom=h.get("rate_headers"),
        disk_free_gib=round(shutil.disk_usage(root).free / 2**30, 1),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    if not a.watch:
        print(json.dumps(snapshot(a.root)))
        return
    d = a.root / "telemetry"
    d.mkdir(exist_ok=True)
    with lock(d), (d / "throughput.jsonl").open("a", buffering=1) as out:
        while True:
            print(json.dumps(snapshot(a.root), separators=(",", ":")), file=out)
            if (a.root / "campaign-stop.json").exists():
                return
            time.sleep(20)


if __name__ == "__main__":
    main()

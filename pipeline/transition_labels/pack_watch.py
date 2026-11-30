"""CPU-only prefetch for the next Batch files. This process cannot call OpenAI."""

import argparse
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .batch import lock
from .budget import CAP, MARGIN, upper
from .corpus import build_pack, packs_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--ahead", type=int, default=96)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    r = a.root
    out = r / "packs"
    guard = r / "pack_watch"
    guard.mkdir(exist_ok=True)
    with lock(guard), ProcessPoolExecutor(a.workers) as pool:
        while True:
            if (r / "campaign-stop.json").is_file():
                break
            with sqlite3.connect(f"file:{r}/budget.sqlite?mode=ro", uri=True) as db:
                first, used, active = db.execute(
                    "SELECT coalesce(max(num),-1)+1,coalesce(sum(coalesce(settled,reserved)),0),count(*)-count(settled) FROM jobs"
                ).fetchone()
                if db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='release_proofs'"
                ).fetchone():
                    used -= db.execute(
                        "SELECT coalesce(sum(released),0) FROM release_proofs"
                    ).fetchone()[0]
            if CAP - MARGIN - used < upper(4000) and not active:
                break
            todo = [
                (r / "catalog.sqlite", out, n)
                for n in range(first, first + a.ahead)
                if not packs_path(out, n).exists()
            ]
            if todo:
                list(pool.map(build_pack, todo))
                print("Prefetch through", todo[-1][2], flush=True)
            time.sleep(10)


if __name__ == "__main__":
    main()

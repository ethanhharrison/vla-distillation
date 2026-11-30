"""Wait for the completed 6k ramp, then run a single capped, restartable paid campaign."""

import argparse
import json
import sqlite3
import time
from pathlib import Path

from openai import APIConnectionError, APIStatusError
from .campaign import drive
from .common import save
from .corpus import PACK
from .budget import Ledger


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--active", type=int, choices=range(1, 1025), default=900)
    p.add_argument("--parallel", type=int, default=3)
    a = p.parse_args()
    r = a.root
    while True:
        if (r / "PAUSE_NEW").exists():
            return
        with sqlite3.connect(f"file:{r}/budget.sqlite?mode=ro", uri=True) as db:
            done, valid = db.execute(
                "SELECT count(settled),coalesce(sum(valid),0) FROM jobs WHERE num<25"
            ).fetchone()
        if done == 25:
            break
        time.sleep(30)
    if valid < 0.99 * 25 * PACK:
        raise RuntimeError(
            "Fewer than 99% valid labels during ramp; investigate before scaling"
        )
    planned = json.loads((r / "catalog.json").read_text())["plan_only"]
    attempts = 0
    while True:
        capacity = a.active
        cap = r / "observed_queue.json"
        if cap.exists() and time.time() - cap.stat().st_mtime < 3600:
            capacity = min(capacity, json.loads(cap.read_text())["active"])
        try:
            drive(
                r,
                capacity,
                min(capacity, a.parallel),
                8,
                planned // PACK,
                rate_window=65,
            )
            save(
                r / "campaign-stop.json",
                {
                    "reason": "operator pause"
                    if (r / "PAUSE_NEW").exists()
                    else "budget or catalog exhausted"
                },
            )
            return
        except BlockingIOError:
            time.sleep(30)
        except (APIConnectionError, APIStatusError) as exc:
            if isinstance(exc, APIStatusError) and exc.status_code == 429:
                from .flex import reset_seconds

                led = Ledger(r / "budget.sqlite")
                try:
                    led.cool(
                        time.time()
                        + max(
                            60.0, reset_seconds(exc.response.headers.get("retry-after"))
                        )
                    )
                finally:
                    led.db.close()
            if isinstance(exc, APIStatusError) and (
                exc.status_code not in (408, 429, 500, 502, 503, 504)
                or getattr(exc, "code", "")
                in ("insufficient_quota", "billing_hard_limit_reached")
            ):
                raise
            attempts += 1
            if attempts > 15:
                raise
            print(
                "Transient API failure; preserving reservations/receipts:",
                type(exc).__name__,
                flush=True,
            )
            time.sleep(min(300, 15 * attempts))


if __name__ == "__main__":
    main()

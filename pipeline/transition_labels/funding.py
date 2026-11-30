"""Choose future, disjoint packs; never alter an existing paid reservation."""

import sqlite3
from contextlib import closing

from .budget import LENT_RPM, upper


def available_rows(root, open_flex, now):
    result = 0
    for n, total in open_flex:
        path = root / "spool" / f"{n:06d}" / "flex-attempts.sqlite"
        if not path.is_file():
            result += total  # Funded; the consumer hasn't opened this pack yet.
            continue
        try:
            with closing(
                sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=1)
            ) as db:
                count, ready = db.execute(
                    "SELECT count(*),coalesce(sum(state='ready' AND ready<=?),0) FROM items",
                    (now,),
                ).fetchone()
        except sqlite3.OperationalError as exc:
            if not any(
                s in str(exc).lower() for s in ("no such table", "locked", "busy")
            ):
                raise
            count = 0
        if count not in (0, total):
            raise ValueError("Incomplete direct pack index")
        result += ready if count else total
    return result


def routes(batch, depth, open_flex, room, has_open, *, ready=None, rate=900):
    bound = 240 * upper(5000)
    depth = min(48, max(0, depth))
    direct = min(2, max(0, depth - open_flex))
    if ready is not None and depth >= 6:
        # A delayed retry is not runnable work. Keep only two minutes of fresh
        # work ready, independently of nearly completed groups awaiting retries.
        want = 2 * min(LENT_RPM, max(680, rate))
        missing = max(0, (want - ready + 239) // 240)
        direct = min(6, max(0, 128 - open_flex), max(direct, missing))
    direct = min(direct, room // (2 * bound))
    if has_open and depth >= 6:
        # Leave room for new direct samples even if every slow Batch file takes
        # the full 24h. This never credits an unbilled or unsettled example.
        runway = 24 if ready is not None else max(0, min(32, depth + 8) - open_flex)
        room_after_direct = max(0, room - 2 * bound * (direct + runway))
        batch = min(batch, room_after_direct // bound)
    # With no outstanding jobs, always permit the final, partially funded
    # Batch file. prepare() enforces the exact per-row bound at the last dollar.
    return ["flex"] * direct + ["batch"] * batch

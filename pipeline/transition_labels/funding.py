"""Choose future, disjoint packs; never alter an existing paid reservation."""

import json
import sqlite3
from contextlib import closing

from .budget import CAP, LENT_RPM, MARGIN, NoRoom, upper
from .common import save


class UnfundableDirectRow(NoRoom):
    def __init__(self, sample_id, bound):
        super().__init__("Remaining budget cannot fund one Flex row at its full bound")
        self.sample_id, self.bound = sample_id, bound


def tail_enabled(root, health, room):
    return (
        0 <= room < 2 * 240 * upper(5000)
        and (root / "flex" / "ALLOW_PARTIAL_FINAL_V1").is_file()
        and not (root / "flex" / "DRAIN").exists()
        and health.get("accepted", 0) > 0
        and health.get("target_packs", 0) > 0
        and not health.get("stop")
    )


def _proof(ledger, n, sample_id, bound):
    jobs, open_jobs = ledger.db.execute(
        "select coalesce(max(num),-1)+1, count(*)-count(settled) from jobs"
    ).fetchone()
    room = CAP - MARGIN - ledger.committed()
    if (
        open_jobs
        or jobs != n
        or not isinstance(sample_id, str)
        or not sample_id
        or not 0 < bound <= 5000
        or not 0 <= room < 2 * upper(bound)
    ):
        raise ValueError("No proof of an exhausted direct tail")
    return dict(
        version=1,
        next_pack=n,
        next_sample_id=sample_id,
        input_bound=bound,
        required_nano=2 * upper(bound),
        remaining_nano=room,
    )


def record_tail(root, ledger, n, row):
    save(
        root / "unfundable-flex-row-v1.json",
        _proof(ledger, n, row.sample_id, row.bound),
    )


def budget_exhausted(root, ledger):
    remaining = CAP - MARGIN - ledger.committed()
    if remaining < 0:
        raise ValueError("Negative remaining budget")
    if remaining <= upper(4000):
        return True  # Original one-attempt Batch threshold.
    path = root / "unfundable-flex-row-v1.json"
    if not path.is_file():
        return False
    record = json.loads(path.read_bytes())
    return record == _proof(
        ledger, record["next_pack"], record["next_sample_id"], record["input_bound"]
    )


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


def routes(
    batch,
    depth,
    open_flex,
    room,
    has_open,
    *,
    ready=None,
    rate=900,
    partial_final=False,
):
    bound = 240 * upper(5000)
    if partial_final and room < 2 * bound:
        # Never base a last partial pack on money that pending calls might release.
        # Even at zero room, prepare must inspect the actual next row to seal.
        return [] if has_open else ["flex"]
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

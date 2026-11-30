"""Single campaign ledger. All amounts are integer nanodollars, never floats."""

import contextlib
import sqlite3
import time


CAP = 1_500_000_000_000
MARGIN = 1_000_000_000  # Leave $1 for metering rounding and preflight calls.
MAX_OUTPUT = 1024
MODEL = "gpt-6.1-terra"
# Terra returned a route-specific 1,000 RPM rejection despite much higher
# generic response headers. Count individual Batch rows as well as Flex calls.
JOINT_RPM = 920
LENT_RPM = 880
# US/global Batch short-context prices, per token. Verified 2026-11-30.
RATES = dict(input=500, read=25, write30=625, write12=1250, output=2500)


class NoRoom(Exception):
    pass


def upper(tokens, output_cap=MAX_OUTPUT):
    if not 1 <= tokens <= 272_000 or output_cap not in (MAX_OUTPUT, 2 * MAX_OUTPUT):
        raise ValueError("Only short-context Batch pricing is authorized")
    return tokens * RATES["write12"] + output_cap * RATES["output"]


def charge(usage, tokens, output_cap=MAX_OUTPUT):
    """Return the full reservation if the provider cannot account for this row."""
    envelope = upper(tokens, output_cap)
    if not usage:
        return envelope
    ni, no = usage["input_tokens"], usage["output_tokens"]
    if not 0 <= ni <= tokens or not 0 <= no <= output_cap:
        raise ValueError("Provider exceeded the preflight envelope; stop submissions")
    detail = usage.get("input_tokens_details") or {}
    if not {"cached_tokens", "cache_write_tokens"} <= detail.keys():
        return ni * RATES["write12"] + no * RATES["output"]
    read, written = detail["cached_tokens"], detail["cache_write_tokens"]
    ttls = detail.get("cache_write_tokens_details") or {}
    short, long = ttls.get("ttl_30m_tokens", 0), ttls.get("ttl_12h_tokens", 0)
    if min(read, written, short, long, ni - read - written, written - short - long) < 0:
        raise ValueError("Invalid or overlapping provider counters")
    # Unknown write TTL is billed at the highest rate, not the default.
    return (
        (ni - read - written) * RATES["input"]
        + read * RATES["read"]
        + short * RATES["write30"]
        + (written - short) * RATES["write12"]
        + no * RATES["output"]
    )


class Ledger:
    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=30, isolation_level=None)
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs(num INTEGER PRIMARY KEY, sha TEXT NOT NULL UNIQUE,
              total INTEGER NOT NULL, reserved INTEGER NOT NULL, settled INTEGER, valid INTEGER);
            CREATE TABLE IF NOT EXISTS shapes(protocol TEXT PRIMARY KEY, ceiling INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS release_proofs(num INTEGER PRIMARY KEY, sha TEXT NOT NULL,
              released INTEGER NOT NULL, proof TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS terminal_clock(num INTEGER PRIMARY KEY, observed REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS progress(num INTEGER PRIMARY KEY, complete INTEGER NOT NULL, failed INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS flex_routes(num INTEGER PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS admissions(at REAL NOT NULL, route TEXT NOT NULL, rows INTEGER NOT NULL);
            CREATE INDEX IF NOT EXISTS wire_at ON admissions(at);
            CREATE TABLE IF NOT EXISTS wire_state(name TEXT PRIMARY KEY, value REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS studies(name TEXT PRIMARY KEY, sha TEXT NOT NULL,
              reserved INTEGER NOT NULL, settled INTEGER);
        """)

    @contextlib.contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def committed(self):
        return self.db.execute(
            "SELECT coalesce(sum(coalesce(settled,reserved)),0) - "
            "(SELECT coalesce(sum(released),0) FROM release_proofs) + "
            "(SELECT coalesce(sum(coalesce(settled,reserved)),0) FROM studies) FROM jobs"
        ).fetchone()[0]

    def study(self, name, sha, reservation, settled=None):
        if (
            name != "paired-quality-v1"
            or len(sha) != 64
            or not 0 < reservation <= 2_000_000_000
        ):
            raise ValueError("Not the approved small quality study")
        if settled is not None and not 0 <= settled <= reservation:
            raise ValueError("Study charge exceeded its reservation")
        with self.transaction():
            row = self.db.execute(
                "SELECT sha,reserved,settled FROM studies WHERE name=?", (name,)
            ).fetchone()
            if row is None:
                if settled is not None or self.committed() + reservation > CAP - MARGIN:
                    raise NoRoom("Study was not funded")
                self.db.execute(
                    "INSERT INTO studies VALUES(?,?,?,NULL)", (name, sha, reservation)
                )
            elif row[:2] != (sha, reservation) or (
                row[2] is not None and settled not in (None, row[2])
            ):
                raise ValueError("Study identity or billing changed")
            elif settled is not None:
                self.db.execute(
                    "UPDATE studies SET settled=? WHERE name=?", (settled, name)
                )

    def release_proven(self, num, sha, old_charge, amount, proof):
        """Append credit for an explicitly rejected, independently metered zero-token request."""
        if not amount:
            return
        with self.transaction():
            job = self.db.execute(
                "SELECT sha,settled FROM jobs WHERE num=?", (num,)
            ).fetchone()
            if (
                job != (sha, old_charge)
                or not 0 < amount <= old_charge
                or len(proof) != 64
            ):
                raise ValueError("No matching settled request manifest")
            old = self.db.execute(
                "SELECT sha,released,proof FROM release_proofs WHERE num=?", (num,)
            ).fetchone()
            if old is not None and old != (sha, amount, proof):
                raise ValueError("Conflicting metering proof")
            self.db.execute(
                "INSERT OR IGNORE INTO release_proofs VALUES(?,?,?,?)",
                (num, sha, amount, proof),
            )

    def recently_finished(self, window):
        return self.db.execute(
            "SELECT count(*) FROM terminal_clock WHERE observed>=?",
            (time.time() - window,),
        ).fetchone()[0]

    def cool(self, until):
        with self.transaction():
            self.db.execute(
                "INSERT INTO wire_state VALUES('cooldown',?) ON CONFLICT(name) DO UPDATE SET value=max(value,excluded.value)",
                (until,),
            )

    def admit(
        self,
        route,
        rows,
        now=None,
        *,
        direct_limit=680,
        batch_limit=920,
    ):
        """Rolling 60s wire budget shared by all transports in this project."""
        if route not in ("batch", "flex") or not 1 <= rows <= 240:
            raise ValueError("Invalid wire admission")
        now = time.time() if now is None else now
        with self.transaction():
            cooldown = self.db.execute(
                "SELECT value FROM wire_state WHERE name='cooldown'"
            ).fetchone()
            if cooldown and now < cooldown[0]:
                return False
            recovering = bool(cooldown and now < cooldown[0] + 900)
            self.db.execute("DELETE FROM admissions WHERE at<=?", (now - 60,))
            both, direct = self.db.execute(
                "SELECT coalesce(sum(rows),0),coalesce(sum(CASE WHEN route='flex' THEN rows ELSE 0 END),0) FROM admissions"
            ).fetchone()
            if (
                both + rows > (640 if recovering else JOINT_RPM)
                or (
                    route == "flex"
                    and direct + rows
                    > min(400 if recovering else LENT_RPM, direct_limit)
                )
                or (route == "batch" and both - direct + rows > min(920, batch_limit))
            ):
                return False
            self.db.execute("INSERT INTO admissions VALUES(?,?,?)", (now, route, rows))
            return True

    def reserve(self, num, sha, total, cost, route="batch"):
        if route not in ("batch", "flex"):
            raise ValueError("Unknown transport")
        if cost <= 0 or total <= 0:
            raise ValueError("Empty reservation")
        with self.transaction():
            existing = self.db.execute(
                "SELECT sha,total,reserved FROM jobs WHERE num=?", (num,)
            ).fetchone()
            if existing:
                is_flex = self.db.execute(
                    "SELECT 1 FROM flex_routes WHERE num=?", (num,)
                ).fetchone()
                if existing != (sha, total, cost) or bool(is_flex) != (route == "flex"):
                    raise ValueError("Cannot change an existing reservation")
                return
            if self.committed() + cost > CAP - MARGIN:
                raise NoRoom("Insufficient unreserved budget")
            self.db.execute(
                "INSERT INTO jobs VALUES(?,?,?,?,NULL,NULL)", (num, sha, total, cost)
            )
            if route == "flex":
                self.db.execute("INSERT INTO flex_routes VALUES(?)", (num,))

    def settle(self, num, sha, actual, valid):
        with self.transaction():
            row = self.db.execute(
                "SELECT sha,reserved,settled,total FROM jobs WHERE num=?", (num,)
            ).fetchone()
            if (
                row is None
                or row[0] != sha
                or not 0 <= actual <= row[1]
                or row[2] not in (None, actual)
                or not 0 <= valid <= row[3]
            ):
                raise ValueError("Invalid or conflicting settlement")
            self.db.execute(
                "UPDATE jobs SET settled=?,valid=? WHERE num=?", (actual, valid, num)
            )
            self.db.execute(
                "INSERT OR IGNORE INTO terminal_clock VALUES(?,?)", (num, time.time())
            )

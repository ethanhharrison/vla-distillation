"""Serve only prepaid, exclusively Flex-routed packs. No automatic tier fallback."""

import argparse
import gzip
import json
import os
import random
import re
import sqlite3
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import httpx2 as httpx
from openai import APIConnectionError, APIStatusError, OpenAI

from . import batch
from .budget import LENT_RPM, Ledger, MAX_OUTPUT, MODEL, charge, upper
from .campaign import finish_rows
from .common import lines, save
from .rate_probe import Pacer, Probe
from .request import unpack


def failure(
    rid, attempts, disposition, status=0, code=None, message="", request_id=None
):
    body = {"error": {"code": code, "message": message[:240]}} if code else {}
    return dict(
        custom_id=rid,
        attempts=attempts,
        disposition=disposition,
        response={"status_code": status, "body": body, "request_id": request_id},
    )


class Pack:
    def __init__(self, root, num, ledger):
        self.root, self.n = root, num
        self.sp = root / "spool" / f"{num:06d}"
        self.c = c = json.loads((self.sp / "manifest.json").read_text())
        self.path = batch.validate_chunk(self.sp, c)
        if c.get("transport") != "flex" or (self.sp / "jobs").exists():
            raise ValueError("Direct request file has a conflicting transport")
        ordered = list(lines(self.path.with_suffix(".map")))
        self.bounds = {r["custom_id"]: r["input_bound"] for r in ordered}
        cost = 2 * sum(upper(r["input_bound"]) for r in ordered)
        paid = ledger.db.execute(
            "SELECT sha,total,reserved FROM jobs JOIN flex_routes USING(num) WHERE num=? AND settled IS NULL",
            (num,),
        ).fetchone()
        if cost != c["reservation"] or paid != (c["sha256"], len(ordered), cost):
            raise ValueError("Missing or underfunded central reservation")
        self.db = sqlite3.connect(
            self.sp / "flex-attempts.sqlite", isolation_level=None
        )
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS items(id TEXT PRIMARY KEY, off INTEGER UNIQUE, state TEXT, tries INTEGER, ready REAL, evidence TEXT)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS capacity_rejections(id TEXT, attempt INTEGER, evidence TEXT NOT NULL, PRIMARY KEY(id,attempt))"
        )
        self.file = self.path.open("rb")
        if not self.db.execute("SELECT count(*) FROM items").fetchone()[0]:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                for record in ordered:
                    off = self.file.tell()
                    entry = json.loads(self.file.readline())
                    if (
                        entry["custom_id"],
                        entry["method"],
                        entry["url"],
                        entry["body"].get("service_tier"),
                        entry["body"]["model"],
                        entry["body"]["max_output_tokens"],
                        entry["body"]["store"],
                    ) != (
                        record["custom_id"],
                        "POST",
                        "/v1/responses",
                        "flex",
                        MODEL,
                        MAX_OUTPUT,
                        False,
                    ):
                        raise ValueError(
                            "Direct assignment does not match the reserved request"
                        )
                    self.db.execute(
                        "INSERT INTO items VALUES(?,?,'ready',0,0,NULL)",
                        (record["custom_id"], off),
                    )
                if self.file.read(1):
                    raise ValueError("Unmapped request")
                self.db.commit()
            except BaseException:
                self.db.rollback()
                raise
        if self.db.execute("SELECT count(*) FROM items").fetchone()[0] != len(ordered):
            raise ValueError("Incomplete durable request index")
        # An interrupted HTTP request may have been billed. Do not issue it again.
        for rid, tries in self.db.execute(
            "SELECT id,tries FROM items WHERE state='intent'"
        ).fetchall():
            self.done(rid, failure(rid, tries, "ambiguous_restart"))
        # Older client versions did not recognize the API's Flex-specific code.
        for rid, raw in self.db.execute(
            """SELECT id,evidence FROM items WHERE state='done' AND tries<5 AND
            json_extract(evidence,'$.disposition')='rejected' AND
            json_extract(evidence,'$.response.status_code')=429 AND
            json_extract(evidence,'$.response.body.error.code')='flex_unavailable'"""
        ).fetchall():
            previous = json.loads(raw)
            previous["disposition"] = "resource_unavailable"
            self.log_capacity(rid, previous)
            self.db.execute(
                "UPDATE items SET state='ready',ready=?,evidence=? WHERE id=?",
                (time.time() + 60, json.dumps(previous), rid),
            )

    def next_ready(self, now):
        return self.db.execute(
            "SELECT id,off,tries FROM items WHERE state='ready' AND ready<=? ORDER BY off LIMIT 1",
            (now,),
        ).fetchone()

    def claim(self, row):
        rid, off, tries = row
        self.file.seek(off)
        req = json.loads(self.file.readline())
        if req["custom_id"] != rid or req["body"].get("service_tier") != "flex":
            raise ValueError("Incorrect direct request or tier")
        changed = self.db.execute(
            "UPDATE items SET state='intent',tries=tries+1 WHERE id=? AND state='ready' AND tries=?",
            (rid, tries),
        )
        if changed.rowcount != 1:
            raise RuntimeError("Duplicate dispatch")
        return req["body"]

    def done(self, rid, evidence):
        self.db.execute(
            "UPDATE items SET state='done',evidence=? WHERE id=?",
            (json.dumps(evidence, separators=(",", ":")), rid),
        )

    def retry_unavailable(self, rid, evidence, after):
        self.log_capacity(rid, evidence)
        self.db.execute(
            "UPDATE items SET state='ready',ready=?,evidence=? WHERE id=? AND state='intent'",
            (after, json.dumps(evidence), rid),
        )

    def log_capacity(self, rid, evidence):
        self.db.execute(
            "INSERT OR IGNORE INTO capacity_rejections VALUES(?,?,?)",
            (rid, evidence["attempts"], json.dumps(evidence, separators=(",", ":"))),
        )

    def retire_unsent(self):
        for rid, tries, old in self.db.execute(
            "SELECT id,tries,evidence FROM items WHERE state='ready'"
        ).fetchall():
            if tries == 0:
                r = failure(rid, 0, "never_dispatched")
            else:
                r = json.loads(old)
                if r["disposition"] != "resource_unavailable":
                    raise ValueError("Unexpected retry state")
            self.done(rid, r)

    def counts(self):
        return dict(self.db.execute("SELECT state,count(*) FROM items GROUP BY state"))

    def finish(self, ledger):
        out = self.root / "labels" / f"{self.n:06d}"
        out.mkdir(parents=True, exist_ok=True)
        dest = out / "responses.jsonl.gz"
        tmp = out / "flex-responses.partial"
        with gzip.open(tmp, "wt") as stream:
            for state, raw in self.db.execute(
                "SELECT state,evidence FROM items ORDER BY off"
            ):
                if state != "done" or not raw:
                    raise ValueError("Unresolved direct request")
                stream.write(raw + "\n")
        os.replace(tmp, dest)
        if self.db.execute("SELECT 1 FROM capacity_rejections LIMIT 1").fetchone():
            tmp = out / "capacity-rejections.partial"
            with gzip.open(tmp, "wt") as f:
                for (raw,) in self.db.execute(
                    "SELECT evidence FROM capacity_rejections ORDER BY id,attempt"
                ):
                    f.write(raw + "\n")
            os.replace(tmp, out / "capacity-rejections.jsonl.gz")
        job = dict(
            id="flexgroup-" + self.c["sha256"][:32],
            transport="flex",
            status="completed",
            aggregation="local request group; individual provider response IDs are recorded per row",
        )
        finish_rows(self.root, self.n, ledger, self.c, job, dest, self.path)
        self.file.close()
        self.db.close()


def send(api, rid, tries, body):
    t = time.monotonic()
    try:
        response = api.responses.with_raw_response.create(
            **body, extra_headers={"X-Client-Request-Id": f"{rid}-f{tries}"}
        )
        h = dict(response.headers)
        b = response.parse().model_dump(mode="json", exclude_none=True)
        row = dict(
            custom_id=rid,
            attempts=tries,
            disposition="response",
            response={
                "status_code": 200,
                "request_id": h.get("x-request-id"),
                "body": b,
            },
        )
    except APIStatusError as exc:
        h = dict(exc.response.headers)
        body = exc.body if isinstance(exc.body, dict) else {}
        err = body.get("error", body)
        if not isinstance(err, dict):
            err = {}
        code = exc.code or err.get("code") or err.get("type") or "unknown"
        disp = (
            "resource_unavailable"
            if exc.status_code == 429
            and code in ("resource_unavailable", "flex_unavailable")
            else "rejected"
        )
        row = failure(
            rid,
            tries,
            disp,
            exc.status_code,
            code,
            str(err.get("message", "")),
            exc.request_id,
        )
    except (APIConnectionError, httpx.HTTPError):
        h = {}
        row = failure(rid, tries, "ambiguous_network")
    public_headers = {
        k: v for k, v in h.items() if k.startswith("x-ratelimit-") or k == "retry-after"
    }
    row["rate_headers"] = public_headers
    row["observed_at"] = time.time()
    return row, public_headers, time.monotonic() - t


def reset_seconds(s):
    if not s:
        return 1.0
    try:
        return float(s)
    except ValueError:
        pass
    parts = re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", str(s))
    return (
        sum(
            float(n) * {"h": 3600, "m": 60, "s": 1, "ms": 0.001}[unit]
            for n, unit in parts
        )
        or 1.0
    )


class Controller:
    def __init__(self):
        self.width = 1
        self.clean = 0
        self.ok = 0
        self.errors = 0
        self.rpm = 120
        self.blocked_until = 0.0
        self.stop = None
        self.last_headers = {}
        self.latency = 0.0
        self.counts = Counter()
        self.recent = deque(maxlen=40)
        self.last_capacity_backoff = 0.0
        self.verified_headroom_at = 0.0
        self.verified_direct_ceiling = 680

    def headroom(self, now):
        return (
            self.ok >= 300
            and 0 <= now - self.verified_headroom_at < 60
            and self.verified_headroom_at > 0
        )

    def observe(self, row, headers, elapsed, now):
        self.latency = (
            elapsed if not self.latency else 0.93 * self.latency + 0.07 * elapsed
        )
        if headers:
            self.last_headers = headers
        body = row["response"]["body"]
        status = row["response"]["status_code"]
        try:
            good = (
                status == 200
                and body.get("model") == MODEL
                and body.get("service_tier") == "flex"
                and body.get("usage")
                and unpack(body)
            )
        except (ValueError, KeyError, TypeError):
            good = False
        capacity = row["disposition"] == "resource_unavailable"
        self.recent.append(capacity)
        if good:
            self.ok += 1
            self.clean += 1
            self.counts["ok"] += 1
            verified = all(
                str(headers.get("x-ratelimit-limit-" + name, "")).isdigit()
                and str(headers.get("x-ratelimit-remaining-" + name, "")).isdigit()
                and int(headers["x-ratelimit-limit-" + name]) >= minimum
                and int(headers["x-ratelimit-remaining-" + name])
                >= 0.7 * int(headers["x-ratelimit-limit-" + name])
                for name, minimum in (
                    ("requests", 10000),
                    ("tokens", 40000000),
                    ("input-images", 120000),
                )
            )
            if verified:
                self.verified_headroom_at = now
                self.verified_direct_ceiling = min(
                    LENT_RPM,
                    int(headers["x-ratelimit-limit-requests"]) // 10,
                    15 * int(headers["x-ratelimit-limit-tokens"]) // (100 * 4200),
                    int(headers["x-ratelimit-limit-input-images"]) // (10 * 12),
                )
            elif any(k.startswith("x-ratelimit-limit-") for k in headers):
                self.verified_headroom_at = 0.0
            if self.clean >= max(1, self.width // 2):
                self.width = min(256, self.width * 2)
                self.clean = 0
            caps = [680 if self.ok >= 240 else 400 if self.ok >= 48 else 120]
            for name, units in (("requests", 1), ("tokens", 4000)):
                lim = headers.get("x-ratelimit-limit-" + name)
                if lim and lim.isdigit():
                    caps.append(max(1, int(int(lim) * 0.70 / units)))
            self.rpm = min(caps)
        else:
            self.errors += 1
            overloaded = (
                len(self.recent) >= 16
                and (
                    sum(self.recent) / len(self.recent) >= 0.75
                    or all(list(self.recent)[-10:])
                )
                and now - self.last_capacity_backoff >= 10
            )
            if not capacity or overloaded:
                self.clean = 0
                self.width = max(1, self.width // 2)
                self.rpm = max(15, self.rpm // 2)
                self.last_capacity_backoff = now
            self.counts[row["disposition"]] += 1
            code = (body.get("error") or {}).get("code")
            if (
                self.ok == 0
                and row["disposition"] != "resource_unavailable"
                or status == 200
                and body.get("service_tier") != "flex"
            ):
                self.stop = "First request did not verify the explicitly requested Flex tier and valid answer"
            elif status in (400, 401, 403, 404) or code in (
                "insufficient_quota",
                "billing_hard_limit_reached",
            ):
                self.stop = f"Direct endpoint rejected the request: {status} {code}"
            elif self.errors - self.counts[
                "resource_unavailable"
            ] >= 4 and self.errors - self.counts["resource_unavailable"] > 0.08 * (
                self.ok + self.errors
            ):
                self.stop = "Too many non-capacity errors; stop direct admissions"
            # A request-specific Flex capacity refusal is not a project quota
            # exhaustion. Honor its Retry-After on that row. Rate-limit refusals
            # and low project headroom apply to all new requests.
            if not capacity or overloaded:
                self.blocked_until = max(
                    self.blocked_until,
                    now
                    + (
                        2.0
                        if capacity
                        else max(2.0, reset_seconds(headers.get("retry-after")))
                    ),
                )
        # Leave headroom for other synchronous clients, including unseen ones.
        for name, needed in (("requests", 2), ("tokens", 4200)):
            rem = headers.get("x-ratelimit-remaining-" + name)
            lim = headers.get("x-ratelimit-limit-" + name)
            if (
                rem
                and rem.isdigit()
                and lim
                and lim.isdigit()
                and int(rem) < max(needed, int(lim) * 0.15)
            ):
                self.blocked_until = max(
                    self.blocked_until,
                    now
                    + max(0.2, reset_seconds(headers.get("x-ratelimit-reset-" + name))),
                )


def run(root):
    froot = root / "flex"
    froot.mkdir(exist_ok=True)
    ledger = Ledger(root / "budget.sqlite")
    ctrl = Controller()
    shapes = Probe(froot, shaping=True)
    pacer = Pacer()
    packs = {}
    pending = {}
    seen_at = 0.0
    pulse_at = 0.0
    lend = False
    if (froot / "halt.json").exists():
        ctrl.stop = json.loads((froot / "halt.json").read_text())["reason"]
    with (
        batch.lock(froot),
        OpenAI(
            base_url="https://api.openai.com/v1",
            max_retries=0,
            timeout=httpx.Timeout(600, connect=15),
            http_client=httpx.Client(
                limits=httpx.Limits(max_connections=260, max_keepalive_connections=220)
            ),
        ) as api,
        ThreadPoolExecutor(256) as pool,
    ):
        while True:
            now = time.time()
            changed = set()
            if now - seen_at >= 2:
                runway = froot / "batch-runway.json"
                info = json.loads(runway.read_text()) if runway.is_file() else {}
                lend = bool(info.get("lend") and 0 <= now - info.get("at", 0) < 120)
                rows = ledger.db.execute(
                    "SELECT num FROM jobs JOIN flex_routes USING(num) WHERE settled IS NULL ORDER BY num"
                ).fetchall()
                for (n,) in rows:
                    if n in packs:
                        continue
                    finished = root / "labels" / f"{n:06d}" / "receipt.json"
                    if finished.exists():
                        receipt = json.loads(finished.read_text())
                        if receipt["job"].get("transport") != "flex":
                            raise ValueError("Conflicting direct receipt")
                        ledger.settle(
                            n,
                            receipt["input_sha"],
                            receipt["accounted_nano"],
                            receipt["valid"],
                        )
                    else:
                        packs[n] = Pack(root, n, ledger)
                        changed.add(n)
                seen_at = now
            if (froot / "DISABLE").exists() and not ctrl.stop:
                ctrl.stop = "Operator disabled direct routing"
            for future in list(pending):
                if not future.done():
                    continue
                pack, rid, tries = pending.pop(future)
                evidence, headers, elapsed = future.result()
                served = evidence["response"]["body"]
                if served.get("usage"):
                    try:
                        charge(served["usage"], pack.bounds[rid])
                    except (KeyError, TypeError, ValueError):
                        save(
                            root / "PAUSE_NEW",
                            {"reason": "unexpected direct metering", "id": rid},
                        )
                        save(
                            froot / "halt.json",
                            {"reason": "unexpected direct metering", "id": rid},
                        )
                        pack.done(rid, evidence)
                        raise
                ctrl.observe(evidence, headers, elapsed, now)
                if (
                    evidence["response"]["status_code"] == 429
                    and evidence["disposition"] != "resource_unavailable"
                ):
                    until = now + max(60.0, reset_seconds(headers.get("retry-after")))
                    ledger.cool(until)
                    ctrl.blocked_until = max(ctrl.blocked_until, until)
                    save(
                        froot / "shared-quota-only.json",
                        {
                            "at": now,
                            "reason": "Direct project rate limit",
                            "cooldown_until": until,
                        },
                    )
                if (
                    evidence["disposition"] == "resource_unavailable"
                    and tries < 5
                    and not ctrl.stop
                ):
                    delay = max(
                        reset_seconds(headers.get("retry-after")), min(120, 2**tries)
                    ) * random.uniform(1, 1.25)
                    pack.retry_unavailable(rid, evidence, now + delay)
                else:
                    pack.done(rid, evidence)
                    changed.add(pack.n)
            if ctrl.stop:
                if not (froot / "halt.json").exists():
                    save(froot / "halt.json", {"reason": ctrl.stop, "at": now})
                for pack in packs.values():
                    pack.retire_unsent()
                changed.update(packs)
            for n in changed:
                pack = packs[n]
                if pack.counts().get("done", 0) == pack.c["count"]:
                    pack.finish(ledger)
                    del packs[n]
            verified = ctrl.headroom(now)
            healthy = verified and ctrl.rpm >= 680 and not ctrl.stop
            target = LENT_RPM if lend else 680
            shape = bool(shapes.target(now, ctrl.ok, ctrl.errors, healthy and lend))
            direct_rpm = (
                min(target, ctrl.verified_direct_ceiling) if healthy else ctrl.rpm
            )
            if now - pulse_at >= 2:
                active = sum(p.counts().get("done", 0) for p in packs.values())
                tails = sum(p.next_ready(now) is None for p in packs.values())
                depth = (
                    0
                    if ctrl.stop
                    else (
                        1 if ctrl.ok < 8 else 3 if ctrl.ok < 96 else min(48, 6 + tails)
                    )
                )
                h = dict(
                    at=now,
                    target_packs=depth,
                    direct_rpm=direct_rpm if ctrl.ok and not ctrl.stop else 0,
                    distinct_quotas=False,
                    verified_headroom=verified,
                    probe_ceiling=target,
                    paced=shape,
                    shape_stage=len(shapes.rows),
                    width=ctrl.width,
                    inflight=len(pending),
                    pending_packs=len(packs),
                    done_in_open_packs=active,
                    accepted=ctrl.ok,
                    errors=ctrl.errors,
                    latency_ewma=ctrl.latency,
                    outcomes=ctrl.counts,
                    rate_headers=ctrl.last_headers,
                    stop=ctrl.stop,
                )
                save(froot / "heartbeat.json", h)
                if now // 60 != pulse_at // 60:
                    print(json.dumps(h), flush=True)
                pulse_at = now
            if ctrl.stop and not packs and not pending:
                return
            if (root / "campaign-stop.json").exists() and not packs and not pending:
                return
            if (
                not ctrl.stop
                and not (froot / "DRAIN").exists()
                and now >= ctrl.blocked_until
            ):
                slots = pacer.allowance(
                    time.monotonic(),
                    direct_rpm,
                    shape,
                    max(0, ctrl.width - len(pending)),
                )
                issued = 0
                no_admission = False
                for pack in packs.values():
                    if issued >= slots or no_admission:
                        break
                    while issued < slots:
                        row = pack.next_ready(now)
                        if not row:
                            break
                        if not ledger.admit("flex", 1, direct_limit=direct_rpm):
                            no_admission = True
                            break
                        rid, _, prior = row
                        body = pack.claim(row)
                        tries = prior + 1
                        future = pool.submit(send, api, rid, tries, body)
                        pending[future] = (pack, rid, tries)
                        issued += 1
                pacer.used(issued, shape)
            if pending:
                wait(pending, timeout=0.3, return_when=FIRST_COMPLETED)
            else:
                time.sleep(0.3 if packs else 1.0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)

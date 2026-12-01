"""Prepare, reserve, submit and reconcile Terra Batch files. No sync inference fallback."""

import argparse
import base64
import gzip
import hashlib
import io
import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import NotFoundError, OpenAI
from PIL import Image

from . import batch, batch_window
from .budget import (
    CAP,
    JOINT_RPM,
    MARGIN,
    MAX_OUTPUT,
    MODEL,
    Ledger,
    NoRoom,
    charge,
    upper,
)
from .common import digest, lines, save, save_lines
from .corpus import build_pack, min_headroom, packs_path
from .data import SLOTS
from .metering import reconcile
from . import prefix_cache
from . import spool_io
from . import funding
from .request import Prompt, unpack


def encode(row):
    meta = json.loads(row["provenance"])
    content, sizes = [], []
    for slot in SLOTS:
        jpeg = row[slot]
        if hashlib.sha256(jpeg).hexdigest() != meta["jpeg_sha256"][slot]:
            raise ValueError(f"JPEG checksum mismatch in {row['id']}/{slot}")
        with Image.open(io.BytesIO(jpeg)) as im:
            if im.format != "JPEG" or im.getexif().get(274, 1) != 1:
                raise ValueError("Unexpected image format or EXIF orientation")
            sizes.append(im.size)
        content += [
            {"type": "input_text", "text": slot.replace("_", " ").upper()},
            {
                "type": "input_image",
                "detail": "high",
                "image_url": "data:image/jpeg;base64,"
                + base64.b64encode(jpeg).decode("ascii"),
            },
        ]
    return meta, {"role": "user", "content": content}, sizes


def ceiling(api, ledger, protocol, sizes, body):
    # The published image tokenization depends on geometry/detail, not pixels.
    # Schema, every text token and all eight fixed support images are held constant.
    key = digest(
        [protocol, sizes, "static-cache-v1"]
        if "prompt_cache_options" in body
        else [protocol, sizes]
    )
    entry = ledger.db.execute(
        "SELECT ceiling FROM shapes WHERE protocol=?", (key,)
    ).fetchone()
    if entry:
        return entry[0]
    keys = ("model", "instructions", "input", "reasoning", "text")
    count = api.responses.input_tokens.count(**{k: body[k] for k in keys}).input_tokens
    limit = count + 128  # Extra headroom for rounding/message framing.
    upper(limit)
    ledger.db.execute("INSERT INTO shapes VALUES(?,?)", (key, limit))
    return limit


def prepare(root, n, api, ledger, prompt, protocol, remaining=None, route="batch"):
    import pyarrow.parquet as pq

    spool = root / "spool" / f"{n:06d}"
    if (spool / "manifest.json").exists():
        return spool, json.loads((spool / "manifest.json").read_text())
    path = packs_path(root / "packs", n)
    if not path.is_file():
        build_pack((root / "catalog.sqlite", root / "packs", n))
    mapping = []
    cost = 0
    sidset = set()
    cache_mode = prefix_cache.mode(root, n, route)
    spool.mkdir(parents=True, exist_ok=True)
    external = spool_io.target(root, n)
    with tempfile.NamedTemporaryFile(
        dir=external.parent if external is not None else spool, delete=False
    ) as tmp:
        temporary = Path(tmp.name)
        try:
            for row in pq.read_table(path).to_pylist():
                meta, query, sizes = encode(row)
                body = prompt.body_with_turn(meta["identity"], query, MODEL)
                body["max_output_tokens"] = MAX_OUTPUT
                if route == "flex":
                    body["service_tier"] = "flex"
                static = prefix_cache.use_static(cache_mode, n, len(mapping))
                if static:
                    body = prefix_cache.static_hint(body)
                bound = ceiling(api, ledger, protocol, sizes, body)
                row_max = upper(bound) * (2 if route == "flex" else 1)
                if remaining is not None and cost + row_max > remaining:
                    if not mapping and route == "flex":
                        raise funding.UnfundableDirectRow(row["id"], bound)
                    break
                if row["id"] in sidset:
                    raise ValueError("Duplicate sample in pack")
                sidset.add(row["id"])
                rid = f"dt1-{row['id']}"
                request = dict(
                    custom_id=rid, method="POST", url=batch.ENDPOINT, body=body
                )
                tmp.write((json.dumps(request, separators=(",", ":")) + "\n").encode())
                mapping.append(
                    dict(
                        custom_id=rid,
                        sample_id=row["id"],
                        input_bound=bound,
                        cache_group="static" if static else "control",
                    )
                )
                cost += row_max
            if tmp.tell() > 190_000_000:
                raise ValueError("Pack exceeds upload size limit")
            if not mapping:
                raise NoRoom("Cannot fund another example")
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    filename = "requests.jsonl"
    p = spool / filename
    spool_io.install(temporary, p, external)
    save_lines(p.with_suffix(".map"), mapping)

    def sha(f):
        with f.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    chunk = {
        "file": filename,
        "sha256": sha(p),
        "map_sha256": sha(p.with_suffix(".map")),
        "count": len(mapping),
        "reservation": cost,
        "bytes": p.stat().st_size,
        "protocol": protocol,
        "transport": route,
    }
    save(spool / "manifest.json", chunk)
    return spool, chunk


class StatusPages:
    """Poll many already-funded provider IDs in a handful of read-only requests."""

    def __init__(self):
        self.at = float("-inf")
        self.rows = {}

    def refresh(self, api, known_ids, now):
        if len(known_ids) < 40:
            return {}
        if now - self.at < 60:
            return self.rows
        rows = {}
        limit = min(4000, max(300, 3 * len(known_ids)))
        for k, job in enumerate(api.batches.list(limit=100), 1):
            if job.id in known_ids:
                rows[job.id] = job
            if len(rows) == len(known_ids) or k >= limit:
                break
        self.rows, self.at = rows, now
        return rows


def collect(root, n, api, ledger, statuses=None):
    spool = root / "spool" / f"{n:06d}"
    c = json.loads((spool / "manifest.json").read_text())
    if c.get("transport", "batch") != "batch":
        raise ValueError("Refusing to send a direct-routed pack to Batch")
    local = root / "labels" / f"{n:06d}" / "receipt.json"
    if local.exists():
        prior = json.loads(local.read_text())
        if prior["input_sha"] != c["sha256"]:
            raise ValueError("Bad collection receipt")
        ledger.settle(n, c["sha256"], prior["accounted_nano"], prior["valid"])
        reconcile(root, n, ledger)
        spool_io.release(root, n, spool / c["file"])
        return "settled"
    receipt = batch.receipt_path(spool, c)
    if not receipt.exists() or not json.loads(receipt.read_text()).get("batch_id"):
        return "ready"
    state = json.loads(receipt.read_text())
    job = (statuses or {}).get(state["batch_id"])
    if job is None or job.status in batch.TERMINAL:
        # The detailed terminal result, including aggregate usage, is the only
        # basis for financial reconciliation. List data alone is never enough.
        job = api.batches.retrieve(state["batch_id"])
    if (
        job.id != state["batch_id"]
        or job.input_file_id != state["file_id"]
        or (job.metadata or {}).get("transition_sha") != c["sha256"]
    ):
        raise ValueError("Provider status disagrees with our immutable input receipt")
    counts = job.request_counts
    if counts and counts.total == c["count"]:
        ledger.db.execute(
            "INSERT INTO progress VALUES(?,?,?) ON CONFLICT(num) DO UPDATE SET complete=excluded.complete, failed=excluded.failed WHERE progress.complete!=excluded.complete OR progress.failed!=excluded.failed",
            (n, counts.completed, counts.failed),
        )
    if job.status not in batch.TERMINAL:
        # A single slow row may hold a 240-row Batch open for tens of minutes.
        # After a full quiet window, only those outstanding rows consume capacity.
        if (
            counts
            and counts.total == c["count"]
            and 0 <= counts.total - counts.completed - counts.failed <= 8
        ):
            small = spool / ("tail-" + job.id + ".json")
            if not small.exists():
                save(small, {"at": time.time()})
            elif time.time() - small.stat().st_mtime >= 65:
                return "tail"
        return job.status
    if job.status == "failed" and not job.in_progress_at and not job.output_file_id:
        save(spool / ("failed-" + job.id + ".json"), job.model_dump(mode="json"))
        errors = {e.code for e in (job.errors.data if job.errors else [])}
        counts = job.request_counts
        if (
            errors
            and errors
            <= {
                "token_limit_exceeded",
                "queue_limit_exceeded",
                "batch_queue_limit_exceeded",
            }
            and (counts is None or counts.completed == 0 and counts.failed == 0)
            and not job.error_file_id
        ):
            # The provider explicitly rejected admission before running any request.
            # Keep the original reservation; a new attempt may reuse that input file.
            attempt = state.get("attempt", 0) + 1
            save(
                receipt,
                dict(
                    file_id=state["file_id"],
                    sha256=c["sha256"],
                    attempt=attempt,
                    retry_after=time.time() + min(900, 60 * 2 ** min(attempt, 4)),
                ),
            )
            return "capacity_rejected"
        raise RuntimeError(f"Provider rejected batch {job.id}; see {spool}/failed.json")
    p = batch.validate_chunk(spool, c)
    out = root / "labels" / f"{n:06d}"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "responses.jsonl.gz"
    tmp = dest.with_suffix(".partial")
    if not dest.exists():
        with gzip.open(tmp, "wt") as raw:
            for fid in (job.output_file_id, job.error_file_id):
                if not fid:
                    continue
                with api.files.with_streaming_response.content(fid) as resp:
                    for line in resp.iter_lines():
                        if line:
                            raw.write(line + "\n")
        os.replace(tmp, dest)
    return finish_rows(root, n, ledger, c, job.model_dump(mode="json"), dest, p)


def finish_rows(root, n, ledger, c, job, dest, p):
    import pyarrow as pa
    import pyarrow.parquet as pq

    is_flex = c.get("transport", "batch") == "flex"
    out = dest.parent
    mapping = {r["custom_id"]: r for r in lines(p.with_suffix(".map"))}
    if (
        len(mapping) != c["count"]
        or hashlib.sha256(p.with_suffix(".map").read_bytes()).hexdigest()
        != c["map_sha256"]
    ):
        raise ValueError("Corrupt request map")
    results = {}
    money = 0
    errors = []
    seen = set()
    with gzip.open(dest, "rt") as raw:
        for line in raw:
            r = json.loads(line)
            rid = r["custom_id"]
            if rid not in mapping or rid in seen:
                raise ValueError("Foreign/duplicate response")
            seen.add(rid)
            body = (r.get("response") or {}).get("body") or {}
            if isinstance(body, str):
                body = {}
            bound = mapping[rid]["input_bound"]
            if not is_flex:
                money += charge(body.get("usage"), bound)
            elif r.get("disposition") == "never_dispatched":
                if body or r.get("attempts") != 0:
                    raise ValueError("Conflicting no-dispatch evidence")
            elif r.get("disposition") == "resource_unavailable" and (
                (r.get("response") or {}).get("status_code") == 429
                and (body.get("error") or {}).get("code")
                in ("resource_unavailable", "flex_unavailable")
                and not body.get("usage")
            ):
                pass  # Documented, uncharged Flex capacity rejection.
            elif (
                body.get("service_tier") == "flex"
                and body.get("model") == MODEL
                and body.get("usage")
            ):
                money += charge(body["usage"], bound)
            else:
                # Missing/ambiguous accounting does not fund another teacher request.
                money += 2 * upper(bound)
            try:
                if (
                    (r.get("response") or {}).get("status_code") != 200
                    or body["model"] != MODEL
                    or (is_flex and body.get("service_tier") != "flex")
                ):
                    raise ValueError("Unexpected response or model")
                results[mapping[rid]["sample_id"]] = unpack(body)
            except (KeyError, ValueError, TypeError) as exc:
                errors.append(dict(id=mapping[rid]["sample_id"], reason=str(exc)))
    for rid in mapping.keys() - seen:
        money += (2 if is_flex else 1) * upper(mapping[rid]["input_bound"])
        errors.append(
            dict(
                id=mapping[rid]["sample_id"],
                reason="no usage reported: " + job["status"],
            )
        )
    rows = pq.read_table(packs_path(root / "packs", n)).to_pylist()
    annotations = []
    joint = []
    for r in rows:
        result = results.pop(r["id"], None)
        if result is None:
            continue
        label = dict(
            id=r["id"],
            seq=r["seq"],
            fold=r["fold"],
            source=r["source"],
            provenance=json.loads(r["provenance"]),
            **result,
            batch_id=None if is_flex else job["id"],
            transport="flex" if is_flex else "batch",
            job_id=job["id"],
            protocol=c["protocol"],
            cache_group=mapping["dt1-" + r["id"]].get("cache_group", "control"),
        )
        annotations.append(label)
        joint.append(
            {
                **r,
                "answer": json.dumps(
                    result["label"], ensure_ascii=False, separators=(",", ":")
                ),
            }
        )
    if results or len(annotations) + len(errors) != len(mapping):
        raise ValueError("Incomplete join")
    save_lines(out / "labels.jsonl", annotations)
    save_lines(out / "errors.jsonl", errors)
    if joint:
        artifact = out / "labeled.parquet"
        partial = artifact.with_suffix(".partial")
        pq.write_table(
            pa.Table.from_pylist(joint),
            partial,
            compression="zstd",
            row_group_size=16,
            use_dictionary=["source", "fold"],
            write_statistics=["seq", "source", "fold"],
        )
        os.replace(partial, artifact)
    save(
        out / "receipt.json",
        dict(
            job=job,
            count=len(mapping),
            valid=len(annotations),
            accounted_nano=money,
            input_sha=c["sha256"],
            protocol=c["protocol"],
        ),
    )
    ledger.settle(n, c["sha256"], money, len(annotations))
    if not is_flex:
        reconcile(root, n, ledger)
    # Input can be regenerated exactly from the durable pack; keep receipts and maps.
    spool_io.release(root, n, p)
    return "settled"


def pace(root, ledger, active, window):
    if not window:
        return active, active
    begin = root / "paced-start.json"
    if not begin.exists():
        n = ledger.db.execute("SELECT coalesce(max(num),-1)+1 FROM jobs").fetchone()[0]
        save(begin, {"first": n})
    since = json.loads(begin.read_text())["first"]
    recent = ledger.db.execute(
        "SELECT complete,failed FROM progress WHERE num>=? AND num NOT IN (SELECT num FROM flex_routes) AND complete+failed>0 ORDER BY num DESC LIMIT 12",
        (since,),
    ).fetchall()
    good, bad = sum(x[0] for x in recent), sum(x[1] for x in recent)
    strict = bad > max(3, 0.015 * (good + bad))
    target = 6 if good < 120 else 12 if good < 720 else 24 if good < 2000 else 40
    # Batch scheduling can leave accepted files waiting for many minutes.
    # Grow the backlog, not the admission rate, after independent clean files
    # confirm the model is serving. Never grow on an empty/stuck queue.
    age = time.time() - begin.stat().st_mtime
    if bad == 0 and sum(c > 0 for c, _ in recent) >= 3:
        if age >= 60 * 60 and good >= 400 and sum(c > 0 for c, _ in recent) >= 6:
            target = 80
        elif age >= 20 * 60 and good >= 240:
            target = 40
        elif age >= 10 * 60 and good >= 60:
            target = max(target, 24)
    if active > 80 and target == 80 and age >= 2 * 3600:
        # Keep a deeper queue only after sustained clean service. New provider
        # files still require atomic rolling-window wire admission.
        large = root / "deep-queue-start.json"
        if good >= 900 and sum(c > 0 for c, _ in recent) >= 10:
            target = 160
            if not large.exists():
                save(large, {"at": time.time()})
            elif time.time() - large.stat().st_mtime >= 90 * 60:
                target = 240
    if active > 240 and age >= 2 * 3600 and not strict:
        health = ledger.db.execute(
            """SELECT count(*),coalesce(sum(complete),0),coalesce(sum(failed),0) FROM
            (SELECT complete,failed FROM progress WHERE num>=? AND num NOT IN (SELECT num FROM flex_routes)
            AND complete+failed>0 ORDER BY num DESC LIMIT 96)""",
            (since,),
        ).fetchone()
        if health[0] >= 48 and health[1] >= 6000 and health[2] == 0:
            # Bound the wider queue by the paid envelope, free disk,
            # actual provider admission and rolling RPM, not arbitrary slots.
            target = active
    available = (
        min(3, active) - ledger.recently_finished(window)
        if strict
        else min(active, target)
    )
    # Leave clearance below 1,000 requests/minute. Batch execution times vary,
    # so go back to the conservative slot limit if the recent acceptance rate drops.
    marker = root / "last-admission.json"
    interval = 24 if strict else (2 if target > 240 else 8 if target >= 160 else 20)
    free = int(
        not marker.exists() or time.time() - marker.stat().st_mtime >= interval
    ) * (3 if target > 240 and not strict else 1)
    return max(0, available), free


def release_archived_inputs(root, ledger, api, seen):
    # Batch finishes out of submission order. One straggler must not retain
    # the uploaded inputs of every subsequent, already-backed-up batch.
    count = 0
    for n, valid, sha in ledger.db.execute(
        "SELECT num,valid,sha FROM jobs WHERE settled IS NOT NULL AND num NOT IN (SELECT num FROM flex_routes) ORDER BY num"
    ):
        if n in seen:
            continue
        folder = root / "labels" / f"{n:06d}"
        archive = folder / "archive.json"
        if not archive.is_file():
            continue
        sp = root / "spool" / f"{n:06d}"
        marker = sp / "upload-released.json"
        if not marker.is_file():
            pack = json.loads(archive.read_text())
            c = json.loads((sp / "manifest.json").read_text())
            receipt = json.loads(batch.receipt_path(sp, c).read_text())
            finished = json.loads((folder / "receipt.json").read_text())
            if (
                pack["num"] != n
                or pack["valid"] != valid
                or finished["input_sha"] != sha
                or c["sha256"] != sha
                or finished["job"]["input_file_id"] != receipt["file_id"]
                or finished["job"]["id"] != receipt["batch_id"]
            ):
                raise ValueError("Refusing to release unmatched provider upload")
            try:
                api.files.delete(receipt["file_id"])
            except NotFoundError:
                pass
            save(
                marker, {"file_id": receipt["file_id"], "batch_id": receipt["batch_id"]}
            )
            count += 1
        seen.add(n)
        if count == 8:
            break


def poll_snapshot(pending, poll_job, parallel, cache):
    now = time.monotonic()
    ttl = min(120, max(20, len(pending) // 2))
    due = [n for n in pending if n not in cache or now - cache[n][0] >= ttl]
    live = {n: cache[n][1] for n in pending if n in cache}
    with ThreadPoolExecutor(parallel) as pool:
        live.update(zip(due, pool.map(poll_job, due), strict=True))
    for n in due:
        if live[n] in ("in_progress", "validating", "finalizing", "tail"):
            cache[n] = (now, live[n])
        else:
            cache.pop(n, None)
    return [live[n] for n in pending]


def batch_headroom(recent_direct, advertised):
    # Leave room for direct demand to grow, not for an idle advertised maximum.
    # The atomic joint limiter still protects the full 60s window.
    return max(240, 920 - min(advertised, (5 * recent_direct + 3) // 4 + 30))


def drive(root, active, parallel, poll, job_limit, rate_window=0):
    from .request import PROMPT, SCHEMA

    if not 1 <= parallel <= active:
        raise ValueError("Invalid concurrency")
    (root / "packs").mkdir(parents=True, exist_ok=True)
    (root / "spool").mkdir(exist_ok=True)
    with (
        batch.lock(root / "spool"),
        OpenAI(base_url="https://api.openai.com/v1", max_retries=0, timeout=180) as api,
    ):
        fmap = batch.stage_support(
            api, root / "support", root / "support_api" / "files.json"
        )
        prompt = Prompt(root / "support", file_ids=fmap)
        protocol = digest(
            [
                MODEL,
                PROMPT,
                SCHEMA,
                prompt.prefix,
                MAX_OUTPUT,
                "low",
                list(SLOTS),
                "high",
            ]
        )
        ledger = Ledger(root / "budget.sqlite")
        cleaned = set()
        polled = {}
        pages = StatusPages()
        local_ids = {}
        open_batch = "SELECT num FROM jobs WHERE settled IS NULL AND num NOT IN (SELECT num FROM flex_routes)"
        while True:
            # First keep locally and regionally verified labels; only then release
            # the campaign's own provider-side input uploads to avoid file quota.
            release_archived_inputs(root, ledger, api, cleaned)
            beacon = root / "flex" / "heartbeat.json"
            direct_health = (
                json.loads(beacon.read_text())
                if beacon.exists()
                and time.time() - beacon.stat().st_mtime < 60
                and not (root / "flex" / "halt.json").exists()
                else {}
            )
            direct_recent = ledger.db.execute(
                "SELECT coalesce(sum(rows),0) FROM admissions WHERE route='flex' AND at>?",
                (time.time() - 60,),
            ).fetchone()[0]
            batch_rpm = batch_headroom(
                direct_recent, direct_health.get("direct_rpm", 0)
            )
            pending = [x[0] for x in ledger.db.execute(open_batch + " ORDER BY num")]
            for n in pending:
                if n not in local_ids:
                    sp = root / "spool" / f"{n:06d}"
                    m = json.loads((sp / "manifest.json").read_text())
                    rp = batch.receipt_path(sp, m)
                    if rp.exists():
                        old_id = json.loads(rp.read_text()).get("batch_id")
                        if old_id:
                            local_ids[n] = old_id
            ids = {local_ids[n] for n in pending if n in local_ids}
            statuses = pages.refresh(api, ids, time.monotonic())

            def poll_job(n):
                # Each thread owns its own SQLite connection; settlements use BEGIN IMMEDIATE.
                local_ledger = Ledger(root / "budget.sqlite")
                try:
                    return collect(root, n, api, local_ledger, statuses)
                finally:
                    local_ledger.db.close()

            states = poll_snapshot(pending, poll_job, parallel, polled)
            for n, status in zip(pending, states, strict=True):
                if status in ("settled", "ready", "capacity_rejected"):
                    local_ids.pop(n, None)
            running = sum(
                x not in ("ready", "capacity_rejected", "settled") for x in states
            )
            tails = states.count("tail")
            # Leave room for up to eight requests on each tail even if they all
            # finish at once. Independent cap bounds the number of open provider files.
            tail_credit = tails - (tails * 8 + 239) // 240
            running -= tail_credit
            available, quota = pace(root, ledger, active, rate_window)
            if (root / "flex").is_dir():
                cold = ledger.db.execute(
                    "SELECT count(*) FROM jobs j LEFT JOIN progress p USING(num) "
                    "WHERE j.settled IS NULL AND coalesce(p.complete,0)+coalesce(p.failed,0)=0 "
                    "AND j.num NOT IN (SELECT num FROM flex_routes)"
                ).fetchone()[0]
                beacon_path = root / "flex" / "batch-runway.json"
                if rate_window:
                    seen = (
                        json.loads(beacon_path.read_text())
                        if beacon_path.is_file()
                        else {}
                    )
                    last = ledger.db.execute(
                        "SELECT max(observed) FROM terminal_clock WHERE num NOT IN (SELECT num FROM flex_routes)"
                    ).fetchone()[0]
                    room = CAP - MARGIN - ledger.committed()
                    is_final = room < 2 * 240 * upper(5000)
                    # Files with just one row outstanding still occupy the slot.
                    # During migration existing paid files are observed, never canceled or duplicated.
                    running += tail_credit
                    tail_credit = 0
                    decision = batch_window.decide(
                        seen,
                        time.time(),
                        executing=running,
                        already_funded=any(
                            s in ("ready", "capacity_rejected") for s in states
                        ),
                        last_settled=last,
                        direct_recent=direct_recent,
                        direct_accepted=direct_health.get("accepted"),
                        finish_budget=is_final
                        and not funding.tail_enabled(root, direct_health, room),
                    )
                    available = quota = int(decision["may_submit_one_batch"])
                else:
                    decision = dict(at=time.time(), lend=False)
                save(beacon_path, {**decision, "cold": cold})
            if "capacity_rejected" in states:
                active = min(active, max(1, running))
                save(root / "observed_queue.json", dict(active=active, at=time.time()))
            before = []
            for n, status in zip(pending, states, strict=True):
                if (
                    status not in ("ready", "capacity_rejected")
                    or len(before) >= min(active, available) - running
                    or len(before) >= quota
                    or (root / "PAUSE_NEW").exists()
                ):
                    continue
                sp = root / "spool" / f"{n:06d}"
                c = json.loads((sp / "manifest.json").read_text())
                rp = batch.receipt_path(sp, c)
                if (
                    rp.exists()
                    and json.loads(rp.read_text()).get("retry_after", 0) > time.time()
                ):
                    continue
                before.append((sp, c))
            if rate_window:
                before = [
                    item
                    for item in before
                    if ledger.admit(
                        "batch",
                        item[1]["count"],
                        batch_limit=batch_rpm,
                    )
                ]
            if rate_window and before:
                save(root / "last-admission.json", {"at": time.time()})
            with ThreadPoolExecutor(parallel) as pool:
                list(pool.map(lambda item: batch.submit_one(api, *item), before))
            pending = [x[0] for x in ledger.db.execute(open_batch)]
            next_n = ledger.db.execute(
                "SELECT coalesce(max(num),-1)+1 FROM jobs"
            ).fetchone()[0]
            jobs = []
            open_flex = ledger.db.execute(
                "SELECT num,total FROM jobs JOIN flex_routes USING(num) WHERE settled IS NULL"
            ).fetchall()
            n_direct = len(open_flex)
            newly_reserved = 0
            stopped = (root / "PAUSE_NEW").exists()
            # A shared volume can fill independently of the campaign. Continue
            # reconciling/archiving open jobs but do not create new large spools.
            disk_ok = shutil.disk_usage(root).free >= min_headroom(root) + (10 << 30)
            external = spool_io.target(root, next_n)
            if external is not None and shutil.disk_usage(
                external.parent
            ).free < 120 * (1 << 30):
                disk_ok = False
            used_batch, used_all = ledger.db.execute(
                """SELECT coalesce(sum(CASE WHEN route='batch' THEN rows ELSE 0 END),0),
                coalesce(sum(rows),0) FROM admissions WHERE at>?""",
                (time.time() - 60,),
            ).fetchone()
            ready_slots = (
                max(
                    0,
                    min(batch_rpm - used_batch, JOINT_RPM - used_all),
                )
                // 240
            )
            quota = min(quota, len(before) + ready_slots)
            stop_n = (
                next_n
                if stopped or not disk_ok
                else min(
                    job_limit,
                    next_n + min(available, active) - len(pending) + tail_credit,
                    next_n + quota - len(before),
                    next_n + active + 12 - len(pending),
                )
            )
            routes = ["batch"] * max(0, stop_n - next_n)
            partial_final = False
            if (
                rate_window
                and not stopped
                and disk_ok
                and direct_health
                and not (root / "flex" / "DRAIN").exists()
            ):
                ready = None
                if (
                    direct_health.get("verified_headroom")
                    and (root / "flex" / "ALLOW_READY_BACKLOG").is_file()
                ):
                    ready = funding.available_rows(root, open_flex, time.time())
                room = CAP - MARGIN - ledger.committed()
                partial_final = funding.tail_enabled(root, direct_health, room)
                routes = funding.routes(
                    len(routes),
                    direct_health["target_packs"],
                    n_direct,
                    room,
                    bool(pending or n_direct),
                    ready=ready,
                    rate=direct_health.get("probe_ceiling", 900),
                    partial_final=partial_final,
                )
            for idx, route in enumerate(routes[: max(0, job_limit - next_n)]):
                n = next_n + idx
                remaining = CAP - MARGIN - ledger.committed()
                try:
                    # Finish pending jobs before opening a partial file near the cap.
                    spool, c = prepare(
                        root,
                        n,
                        api,
                        ledger,
                        prompt,
                        protocol,
                        remaining
                        if not pending
                        and not n_direct
                        and not newly_reserved
                        and (route == "batch" or partial_final)
                        else None,
                        route,
                    )
                    actual_route = c.get("transport", "batch")
                    ledger.reserve(
                        n, c["sha256"], c["count"], c["reservation"], actual_route
                    )
                    newly_reserved += 1
                except NoRoom as exc:
                    if isinstance(exc, funding.UnfundableDirectRow):
                        if not partial_final or pending or n_direct or newly_reserved:
                            raise
                        funding.record_tail(root, ledger, n, exc)
                    stopped = True
                    # A prepared file without any reservation was never uploaded.
                    # The final sub-pack may shrink after pending jobs settle.
                    orphan = root / "spool" / f"{n:06d}"
                    if not ledger.db.execute(
                        "SELECT 1 FROM jobs WHERE num=?", (n,)
                    ).fetchone():
                        if (orphan / "jobs").exists():
                            raise ValueError("Unbudgeted remote attempt")
                        for fname in (
                            "manifest.json",
                            "requests.jsonl",
                            "requests.map",
                        ):
                            if fname == "requests.jsonl":
                                spool_io.release(root, n, orphan / fname)
                            else:
                                (orphan / fname).unlink(missing_ok=True)
                    break
                if actual_route == "batch":
                    jobs.append((spool, c))
            if rate_window:
                jobs = [
                    item
                    for item in jobs
                    if ledger.admit(
                        "batch",
                        item[1]["count"],
                        batch_limit=batch_rpm,
                    )
                ]
            if rate_window and jobs:
                save(root / "last-admission.json", {"at": time.time()})
            with ThreadPoolExecutor(parallel) as pool:
                list(pool.map(lambda item: batch.submit_one(api, *item), jobs))
            stats = ledger.db.execute(
                "SELECT count(*),sum(total),sum(valid),sum(settled) FROM jobs"
            ).fetchone()
            print(
                "jobs, submitted, valid, accounted nano:",
                stats,
                "incl outstanding:",
                ledger.committed(),
                flush=True,
            )
            if (
                not pending
                and not n_direct
                and not newly_reserved
                and (stopped or next_n >= job_limit)
            ):
                return
            time.sleep(poll)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--active", type=int, default=4)
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument(
        "--job-limit",
        type=int,
        required=True,
        help="1 for canary; increase only after validation",
    )
    p.add_argument("--poll", type=int, default=60)
    a = p.parse_args()
    drive(a.root, a.active, a.parallel, max(20, a.poll), a.job_limit)


if __name__ == "__main__":
    main()

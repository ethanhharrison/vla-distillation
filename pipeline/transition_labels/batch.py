"""Build immutable Batch JSONL files locally, explicitly submit, then collect by custom_id."""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import APIStatusError, OpenAI

from .common import digest, lines, save, save_lines
from .request import Prompt, image_bytes, request_id, unpack

ENDPOINT = "/v1/responses"
TERMINAL = {"completed", "expired", "failed", "cancelled"}


@contextlib.contextmanager
def lock(folder):
    # One submitter/collector per spool on a shared filesystem (flock-capable).
    with (folder / ".lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def stage_support(api, support, dest):
    Prompt(support)  # Validate canonical support and all images before uploading.
    dest.parent.mkdir(parents=True, exist_ok=True)
    with lock(dest.parent):
        mapping = json.loads(dest.read_text()) if dest.exists() else {}
        for r in lines(support / "samples.jsonl"):
            for im in r["images"].values():
                sha = im["sha256"]
                if sha not in mapping:
                    f = api.files.create(
                        purpose="vision",
                        file=(sha + ".jpg", image_bytes(support, im), "image/jpeg"),
                    )
                    mapping[sha] = f.id
                    save(dest, mapping)
    return mapping


def build(
    query,
    support,
    dest,
    model,
    max_requests,
    max_bytes=80_000_000,
    per_file=1000,
    support_files=None,
):
    if dest.exists():
        raise FileExistsError("Choose a new spool, or reuse its existing manifest")
    if not 1 <= max_bytes <= 190_000_000 or not 1 <= per_file <= 50_000:
        raise ValueError("Invalid file limits")
    if max_requests < 1:
        raise ValueError("Request ceiling must be positive")
    seen = set()
    prompt = Prompt(
        support,
        file_ids=json.loads(support_files.read_text())
        if support_files is not None
        else None,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(dir=dest.parent))
    try:
        chunks = []
        part = None
        mapping = []
        size = 0

        def finish():
            if part is None:
                return
            part.close()
            path = Path(part.name)
            with path.open("rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            sidecar = path.with_suffix(".map")
            save_lines(sidecar, mapping)
            with sidecar.open("rb") as f:
                map_sha = hashlib.file_digest(f, "sha256").hexdigest()
            chunks.append(
                {
                    "file": path.name,
                    "sha256": sha,
                    "map_sha256": map_sha,
                    "count": len(mapping),
                    "bytes": size,
                }
            )

        try:
            for row in lines(query / "samples.jsonl"):
                if len(seen) >= max_requests or row["id"] in seen:
                    raise ValueError("Duplicate IDs or request ceiling exceeded")
                seen.add(row["id"])
                body = prompt.body(query, row, model)
                rid = "tr-" + digest([row["id"], request_id(body)])[:40]
                item = {
                    "custom_id": rid,
                    "method": "POST",
                    "url": ENDPOINT,
                    "body": body,
                }
                line = (json.dumps(item, separators=(",", ":")) + "\n").encode()
                if len(line) > max_bytes:
                    raise ValueError("One request exceeds the file size limit")
                if (
                    part is None
                    or size + len(line) > max_bytes
                    or len(mapping) >= per_file
                ):
                    finish()
                    mapping = []
                    size = 0
                    part = (temp / f"part-{len(chunks):05d}.jsonl").open("wb")
                part.write(line)
                size += len(line)
                mapping.append({"custom_id": rid, "sample_id": row["id"]})
            finish()
            if not seen:
                raise ValueError("Empty dataset")
        finally:
            if part and not part.closed:
                part.close()
        save(
            temp / "manifest.json",
            dict(
                version=1,
                model=model,
                endpoint=ENDPOINT,
                count=len(seen),
                chunks=chunks,
            ),
        )
        os.rename(temp, dest)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise


def receipt_path(root, c):
    return root / "jobs" / (c["sha256"] + ".json")


def validate_chunk(root, c):
    p = root / c["file"]
    with p.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != c["sha256"]:
            raise ValueError("Input JSONL changed after planning")
    with p.with_suffix(".map").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != c["map_sha256"]:
            raise ValueError("Sample mapping changed after planning")
    return p


def submit_one(api, root, c):
    if c.get("transport", "batch") != "batch":
        raise ValueError("Cannot upload a direct-assigned request file to Batch")
    receipt = receipt_path(root, c)
    state = json.loads(receipt.read_text()) if receipt.exists() else {}
    if state.get("batch_id"):
        return
    path = validate_chunk(root, c)
    if not state.get("file_id"):
        with path.open("rb") as f:
            uploaded = api.files.create(file=f, purpose="batch")
        state = {"file_id": uploaded.id, "sha256": c["sha256"]}
        save(receipt, state)
    # Persist intent before create. A timeout is ambiguous: a new submission is
    # forbidden until the existing remote job has been found, even after a restart.
    if state.get("attempted"):
        for job in api.batches.list(limit=100):
            if (
                job.input_file_id == state["file_id"]
                and (job.metadata or {}).get("transition_sha") == c["sha256"]
                and int((job.metadata or {}).get("attempt", 0))
                == state.get("attempt", 0)
            ):
                state.update(batch_id=job.id, status=job.status)
                save(receipt, state)
                return
        raise RuntimeError(
            "Unresolved prior create for "
            + state["file_id"]
            + "; verify remotely before retrying"
        )
    state["attempted"] = True
    save(receipt, state)
    attempt = state.get("attempt", 0)
    suffix = f"-{attempt}" if attempt else ""
    try:
        job = api.batches.create(
            input_file_id=state["file_id"],
            endpoint=ENDPOINT,
            completion_window="24h",
            metadata={
                "transition_sha": c["sha256"],
                **({"attempt": str(attempt)} if attempt else {}),
            },
            extra_headers={"Idempotency-Key": "transition-" + c["sha256"] + suffix},
        )
    except APIStatusError as exc:
        if exc.status_code in (400, 401, 403, 404, 413, 422, 429):
            state.update(attempted=False, rejected_status=exc.status_code)
            save(receipt, state)
        raise
    state.update(batch_id=job.id, status=job.status)
    save(receipt, state)


def reconcile(root, c, job, records):
    path = validate_chunk(root, c)
    expected = {v["custom_id"]: v["sample_id"] for v in lines(path.with_suffix(".map"))}
    # The index is small; check it against the immutable input without loading a
    # batch's worth of images at once.
    if len(expected) != c["count"] or expected.keys() != {
        r["custom_id"] for r in lines(path)
    }:
        raise ValueError("Input/sidecar IDs disagree")
    out = []
    failed = []
    seen = set()
    for r in records:
        rid = r["custom_id"]
        if rid not in expected or rid in seen:
            raise ValueError("Unexpected or duplicate output ID")
        seen.add(rid)
        response = r.get("response") or {}
        sid = expected[rid]
        if r.get("error") or response.get("status_code") != 200:
            code = (r.get("error") or {}).get("code") or (
                response.get("body") or {}
            ).get("error", {}).get("code")
            failed.append(
                dict(
                    id=sid,
                    custom_id=rid,
                    reason=code or str(response.get("status_code")),
                )
            )
            continue
        try:
            normalized = unpack(response["body"])
        except (ValueError, TypeError, KeyError) as exc:
            failed.append(
                dict(
                    id=sid,
                    custom_id=rid,
                    reason="invalid_annotation:" + type(exc).__name__,
                )
            )
            continue
        out.append(dict(id=sid, custom_id=rid, **normalized))
    for rid in sorted(expected.keys() - seen):
        failed.append(
            dict(id=expected[rid], custom_id=rid, reason="missing:" + job.status)
        )
    folder = root / "collected" / c["sha256"]
    save_lines(folder / "labels.jsonl", out)
    save_lines(folder / "errors.jsonl", failed)
    return len(out), len(failed)


def collect_one(api, root, c):
    receipt = receipt_path(root, c)
    if not receipt.exists():
        return 0, 0
    s = json.loads(receipt.read_text())
    if s.get("collected"):
        return s["valid"], s["failed"]
    if not s.get("batch_id"):
        return 0, 0
    job = api.batches.retrieve(s["batch_id"])
    s["status"] = job.status
    save(receipt, s)
    if job.status not in TERMINAL:
        return 0, 0

    def records():
        for file_id in (job.output_file_id, job.error_file_id):
            if not file_id:
                continue
            with api.files.with_streaming_response.content(file_id) as result:
                for line in result.iter_lines():
                    if line:
                        yield json.loads(line)

    valid, failed = reconcile(root, c, job, records())
    s.update(
        collected=True,
        valid=valid,
        failed=failed,
        output_file_id=job.output_file_id,
        error_file_id=job.error_file_id,
    )
    save(receipt, s)
    return valid, failed


def submit(api, root, max_requests, max_active, parallel):
    m = json.loads((root / "manifest.json").read_text())
    if max_requests < m["count"] or min(max_active, parallel) < 1:
        raise ValueError(
            "Request ceiling lower than spool size, or invalid concurrency"
        )
    active = 0
    todo = []
    for c in m["chunks"]:
        p = receipt_path(root, c)
        s = json.loads(p.read_text()) if p.exists() else {}
        if s.get("batch_id"):
            if s.get("status") not in TERMINAL:
                job = api.batches.retrieve(s["batch_id"])
                s["status"] = job.status
                save(p, s)
            active += int(s["status"] not in TERMINAL)
        else:
            todo.append(c)
    with ThreadPoolExecutor(parallel) as pool:
        list(
            pool.map(
                lambda c: submit_one(api, root, c), todo[: max(0, max_active - active)]
            )
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    for k in ("query", "support", "out"):
        b.add_argument("--" + k, type=Path, required=True)
    b.add_argument("--model", default="gpt-6.1-terra")
    b.add_argument("--max-requests", type=int, required=True)
    b.add_argument(
        "--support-files",
        type=Path,
        help="Map from optional stage-support; otherwise inline all JPEGs",
    )
    b.add_argument("--file-bytes", type=int, default=80_000_000)
    b.add_argument("--per-file", type=int, default=1000)
    for cmd in ("submit", "drive"):
        s = sub.add_parser(cmd)
        s.add_argument("--spool", type=Path, required=True)
        s.add_argument("--max-requests", type=int, required=True)
        s.add_argument("--active-files", type=int, default=3)
        s.add_argument("--parallel", type=int, default=2)
        if cmd == "drive":
            s.add_argument("--poll-seconds", type=int, default=120)
    c = sub.add_parser("collect")
    c.add_argument("--spool", type=Path, required=True)
    c.add_argument("--parallel", type=int, default=3)
    st = sub.add_parser("stage-support")
    st.add_argument("--support", type=Path, required=True)
    st.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.cmd == "stage-support":
        with OpenAI(max_retries=4, timeout=180) as api:
            stage_support(api, a.support, a.out)
        return
    if a.cmd == "build":
        build(
            a.query,
            a.support,
            a.out,
            a.model,
            a.max_requests,
            a.file_bytes,
            a.per_file,
            a.support_files,
        )
        return
    with lock(a.spool), OpenAI(max_retries=4, timeout=180) as api:
        manifest = json.loads((a.spool / "manifest.json").read_text())
        chunks = manifest["chunks"]
        while True:
            if a.cmd in ("drive", "submit"):
                try:
                    submit(api, a.spool, a.max_requests, a.active_files, a.parallel)
                except APIStatusError as exc:
                    if (
                        a.cmd != "drive"
                        or exc.status_code != 429
                        or exc.code == "insufficient_quota"
                    ):
                        raise
                    retry = exc.response.headers.get("retry-after", "")
                    delay = max(
                        30,
                        a.poll_seconds,
                        float(retry) if retry.replace(".", "", 1).isdigit() else 0,
                    )
                    print(f"Batch rate limit; retrying in {delay:g}s.", flush=True)
                    time.sleep(delay)
                    continue
                if a.cmd == "submit":
                    return
            with ThreadPoolExecutor(a.parallel) as pool:
                counts = list(pool.map(lambda c: collect_one(api, a.spool, c), chunks))
            valid, failed = sum(v for v, _ in counts), sum(e for _, e in counts)
            print("Valid labels:", valid, "missing/invalid:", failed, flush=True)
            if a.cmd == "collect" or valid + failed == manifest["count"]:
                return
            time.sleep(max(30, a.poll_seconds))


if __name__ == "__main__":
    main()

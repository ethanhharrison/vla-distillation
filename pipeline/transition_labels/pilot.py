"""Exactly four queries x three models. No Batch submission or training is performed."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

from .common import digest, lines, save
from .request import MODELS, Prompt, request_id, unpack, validate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("support", "query", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--confirm-requests", type=int, required=True)
    a = p.parse_args()
    rows = list(lines(a.query / "samples.jsonl"))
    if (
        len(rows) != 4
        or len({r["identity"] for r in rows}) != 4
        or a.confirm_requests != 12
    ):
        p.error(
            "Refusing to run anything other than four distinct query episodes x three models"
        )
    prompt = Prompt(a.support)
    client = OpenAI(max_retries=3, timeout=180.0)
    index = []
    for r in rows:
        hashes = set()
        for model in MODELS:
            b = prompt.body(a.query, r, model)
            hashes.add(digest({k: v for k, v in b.items() if k != "model"}))
            index.append((r["id"], model, request_id(b), b))
        if len(hashes) != 1:
            raise ValueError("Non-model inputs differ!")

    def call(job):
        sid, model, rid, body = job
        dest = a.out / (rid + ".json")
        if dest.exists():
            old = json.loads(dest.read_text())
            if (old["id"], old["request_id"], old["model"]) != (sid, rid, model):
                raise ValueError("Stale result")
            validate(old["label"])
            return
        then = time.monotonic()
        response = client.responses.create(
            **body, extra_headers={"Idempotency-Key": rid}
        )
        result = unpack(response.model_dump())
        save(
            dest,
            dict(
                **result,
                id=sid,
                model=model,
                request_id=rid,
                latency_s=time.monotonic() - then,
            ),
        )
        print(f"{sid} {model}: complete", flush=True)

    save(
        a.out / "plan.json",
        [
            {"id": sid, "model": model, "request_id": rid}
            for sid, model, rid, _ in index
        ],
    )
    try:
        with ThreadPoolExecutor(max(1, min(a.workers, 12))) as pool:
            list(pool.map(call, index))
    except Exception as exc:
        # Never print request bodies, authorization headers, or error payloads.
        raise SystemExit(
            f"Pilot failed: {type(exc).__name__}, status={getattr(exc, 'status_code', None)}, code={getattr(exc, 'code', None)}"
        ) from None
    finally:
        client.close()


if __name__ == "__main__":
    main()

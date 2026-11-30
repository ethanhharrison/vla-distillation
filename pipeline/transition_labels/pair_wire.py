"""Bounded, restartable paid quality study. Never writes training labels."""

import argparse
import json
import statistics
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from openai import OpenAI

from .batch import lock
from .budget import LENT_RPM, MAX_OUTPUT, MODEL, Ledger, charge, upper
from .common import digest, save
from .flex import reset_seconds, send
from .pair_study import NAME, decode


def verified_plan(out):
    p = json.loads((out / "plan.json").read_text())
    cases = json.loads((out / "cases.json").read_text())
    if (
        p["training"] is not False
        or p["name"] != NAME
        or p["case_sha"] != digest(cases)
        or len(cases) != 24
    ):
        raise ValueError("Study cases changed")
    rows = {r["key"]: r for r in p["requests"]}
    if len(rows) != 72 or len(p["requests"]) != 72:
        raise ValueError("Duplicate or incomplete study")
    unique = set()
    for i, pair in enumerate(cases):
        ids = [m["id"] for m in pair]
        if (
            len(pair) != 2
            or any(m["fold"] != "val" for m in pair)
            or pair[0]["provenance"]["org"] == pair[1]["provenance"]["org"]
        ):
            raise ValueError("Incorrect validation pair")
        for m in pair:
            if m["identity"] in unique:
                raise ValueError("Repeated study trajectory")
            unique.add(m["identity"])
        for k, expected in (("a", ids[:1]), ("b", ids[1:]), ("pair", ids)):
            row = rows[f"{i:02d}-{k}"]
            b = json.loads((out / "requests" / (row["key"] + ".json")).read_text())
            if (
                row["ids"] != expected
                or digest(b) != row["sha"]
                or b["model"] != MODEL
                or b["service_tier"] != "flex"
                or b["store"] is not False
                or b["reasoning"] != {"effort": "low"}
                or row["output_cap"] != b["max_output_tokens"]
                or b["max_output_tokens"] != len(expected) * MAX_OUTPUT
            ):
                raise ValueError("Study request no longer matches its reservation")
    reservation = sum(
        2 * upper(r["input_bound"], r["output_cap"]) for r in rows.values()
    )
    if reservation != p["reserved_nano"] or not 0 < reservation <= 2_000_000_000:
        raise ValueError("Study reservation disagrees")
    return p


def assess(row, evidence, elapsed):
    resp = evidence["response"]
    b = resp["body"]
    status = resp["status_code"]
    unavailable = (
        evidence["disposition"] == "resource_unavailable"
        and status == 429
        and not b.get("usage")
        and (b.get("error") or {}).get("code")
        in ("flex_unavailable", "resource_unavailable")
    )
    cost = 2 * upper(row["input_bound"], row["output_cap"])
    if unavailable:
        cost = 0
    elif b.get("usage") and b.get("service_tier") == "flex" and b.get("model") == MODEL:
        cost = charge(b["usage"], row["input_bound"], row["output_cap"])
    try:
        labels = decode(b, row["ids"]) if status == 200 else {}
    except (KeyError, ValueError, TypeError):
        labels = {}
    return dict(
        evidence=evidence,
        elapsed=elapsed,
        nano=cost,
        unavailable=unavailable,
        labels=labels,
        wrong_tier=status == 200 and b.get("service_tier") != "flex",
    )


def last(out, key):
    paths = sorted((out / "attempts" / key).glob("*.json"))
    return (len(paths), json.loads(paths[-1].read_text())) if paths else (0, {})


def summarize(out, plan):
    stats = {
        k: dict(
            requests=0,
            valid=0,
            attempts=0,
            service_seconds=0.0,
            nano=0,
            lats=[],
            ambiguous=0,
        )
        for k in ("single", "pair")
    }
    labels = {"single": {}, "pair": {}}
    for row in plan["requests"]:
        kind = "pair" if len(row["ids"]) == 2 else "single"
        s = stats[kind]
        s["requests"] += 1
        for path in sorted((out / "attempts" / row["key"]).glob("*.json")):
            a = json.loads(path.read_text())
            s["attempts"] += 1
            if a["state"] == "intent":
                s["nano"] += 2 * upper(row["input_bound"], row["output_cap"])
                s["ambiguous"] += 1
                continue
            s["service_seconds"] += a["elapsed"]
            s["nano"] += a["nano"]
            if a["labels"]:
                if labels[kind].keys() & a["labels"].keys():
                    raise ValueError("Repeated paid label")
                labels[kind].update(a["labels"])
                s["valid"] += len(a["labels"])
                s["lats"].append(a["elapsed"])
    for s in stats.values():
        lats = s.pop("lats")
        s["median_accepted_request_seconds"] = statistics.median(lats) if lats else None
        s["labels_per_attempt"] = s["valid"] / max(1, s["attempts"])
        s["labels_per_worker_second"] = s["valid"] / max(1, s["service_seconds"])
        s["usd_per_1000_valid"] = s["nano"] / 1e6 / s["valid"] if s["valid"] else None
    return {
        "stats": stats,
        "labels": labels,
        "plan_sha": digest(plan),
        "training": False,
    }


def run(root):
    out = root / "studies" / NAME
    plan = verified_plan(out)
    ledger = Ledger(root / "budget.sqlite")
    with lock(out):
        if (out / "settled.json").is_file():
            return
        ledger.study(NAME, digest(plan), plan["reserved_nano"])
        guard = out / "start.json"
        if not guard.exists():
            save(guard, {"at": time.time()})
        deadline = json.loads(guard.read_text())["at"] + 55 * 60
        active = {}
        due = {}
        attempts = {}
        requests = {r["key"]: r for r in plan["requests"]}
        for k in requests:
            tries, a = last(out, k)
            attempts[k] = tries
            if not tries:
                due[k] = 0
            elif a.get("unavailable") and tries < 8:
                due[k] = a["retry_at"]
            # A durable intent without a reply may have been billed. Never retry it.
        next_wire = 0.0
        halted = False
        with (
            OpenAI(
                base_url="https://api.openai.com/v1", max_retries=0, timeout=300
            ) as api,
            ThreadPoolExecutor(8) as pool,
        ):
            while due or active:
                now = time.time()
                for future in list(active):
                    if not future.done():
                        continue
                    k, p, sent = active.pop(future)
                    row = requests[k]
                    e, h, elapsed = future.result()
                    receipt = assess(row, e, elapsed)
                    retry_at = now + max(
                        1.0, reset_seconds(h.get("retry-after")), 2 ** attempts[k]
                    ) * (1 + int(row["sha"][:2], 16) / 2048)
                    receipt.update(
                        state="received",
                        sent=sent,
                        received=now,
                        retry_at=retry_at,
                        sha=row["sha"],
                    )
                    save(p, receipt)
                    if receipt["unavailable"] and attempts[k] < 8:
                        due[k] = retry_at
                    if (
                        e["response"]["status_code"] == 429
                        and not receipt["unavailable"]
                    ):
                        ledger.cool(now + max(60, reset_seconds(h.get("retry-after"))))
                    if receipt["wrong_tier"] or e["response"]["status_code"] in (
                        400,
                        401,
                        403,
                        404,
                    ):
                        halted = True
                if (
                    now >= deadline
                    or halted
                    or (root / "PAUSE_NEW").exists()
                    or (root / "flex/halt.json").exists()
                ):
                    # A maintenance pause must not invalidate an ongoing comparison.
                    if now >= deadline or halted or (root / "flex/halt.json").exists():
                        due.clear()
                elif now >= next_wire and len(active) < 8:
                    k = next((key for key, at in due.items() if at <= now), None)
                    if k is not None and ledger.admit("flex", 1, direct_limit=LENT_RPM):
                        due.pop(k)
                        attempts[k] += 1
                        row = requests[k]
                        b = json.loads((out / "requests" / (k + ".json")).read_text())
                        if digest(b) != row["sha"]:
                            raise ValueError("Request changed")
                        p = out / "attempts" / k / f"{attempts[k]:02d}.json"
                        if p.exists():
                            raise ValueError("Repeated study attempt")
                        save(p, dict(state="intent", sha=row["sha"], sent=now))
                        f = pool.submit(send, api, "dt-pair-study-" + k, attempts[k], b)
                        active[f] = (k, p, now)
                        next_wire = (
                            now + 1.15
                        )  # Small share of the common project allowance.
                if active:
                    wait(active, timeout=0.35, return_when=FIRST_COMPLETED)
                elif due:
                    time.sleep(min(4, max(0.25, min(due.values()) - time.time())))
        summary = summarize(out, plan)
        actual = sum(v["nano"] for v in summary["stats"].values())
        ledger.study(NAME, digest(plan), plan["reserved_nano"], actual)
        save(
            out / "settled.json",
            {
                **summary,
                "nano": actual,
                "completed_at": time.time(),
                "started_at": json.loads(guard.read_text())["at"],
            },
        )
        print(json.dumps(summary["stats"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    run(ap.parse_args().root)

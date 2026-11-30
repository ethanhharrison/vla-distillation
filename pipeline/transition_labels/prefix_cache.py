"""Test billing-only cache hints without changing the teacher-visible prefix."""

import hashlib
import json

from .budget import charge
from .common import lines, save


def static_hint(body):
    # Demonstration answers are strings, not structured blocks. Mark the last
    # image of the second demonstration without changing
    # any message, image ID, content ordering or query-specific token.
    turns = list(body["input"])
    if [t["role"] for t in turns] != ["user", "assistant", "user", "assistant", "user"]:
        raise ValueError("Unexpected teacher demonstration layout")
    demo = turns[-3]
    content = list(demo["content"])
    last = content[-1]
    if last["type"] != "input_image" or not last.get("file_id"):
        raise ValueError("Expected the last fixed support image, not a query image")
    content[-1] = {**last, "prompt_cache_breakpoint": {"mode": "explicit"}}
    turns[-3] = {**demo, "content": content}
    return {**body, "input": turns, "prompt_cache_options": {"mode": "explicit"}}


def compare(requests, labels):
    groups = {
        name: dict(expected=0, valid=0, cost_nano=0, tokens=0, read=0)
        for name in ("static", "control")
    }
    seen = set()
    for row in requests:
        k = row["sample_id"]
        if k in seen:
            raise ValueError("Duplicate teacher request")
        seen.add(k)
        group = groups[row.get("cache_group", "control")]
        group["expected"] += 1
        if k not in labels:
            continue
        u = labels[k]["usage"]
        group["valid"] += 1
        group["tokens"] += u["input_tokens"]
        group["read"] += u["input_tokens_details"]["cached_tokens"]
        group["cost_nano"] += charge({**u, "output_tokens": 0}, row["input_bound"])
    if set(labels) - seen:
        raise ValueError("Unrecognized teacher result")
    t, c = groups["static"], groups["control"]
    clean = all(g["expected"] == g["valid"] and g["valid"] >= 12 for g in (t, c))
    # Same fixed model-visible token count, >=4% measured saving on inputs,
    # no invalid labels or missing metering. Output length is not a cost signal
    # for the decision: the two randomized groups label different transitions.
    cheaper = (
        clean
        and t["tokens"] * c["valid"] == c["tokens"] * t["valid"]
        and (100 * t["cost_nano"] * c["valid"] <= 96 * c["cost_nano"] * t["valid"])
    )
    return {"use_static": bool(cheaper), "groups": groups}


def mode(root, n, route="batch"):
    stem = "prefix-cache-flex" if route == "flex" else "prefix-cache"
    config = root / (stem + "-trial.json")
    if (
        route == "flex"
        and not config.exists()
        and (root / "flex" / "ENABLE_PREFIX_TRIAL").is_file()
    ):
        # The exclusively locked dispatcher calls this only for a new pack.
        save(config, {"num": n})
    if not config.is_file():
        return "control"
    trial = json.loads(config.read_text())["num"]
    if n == trial:
        return "trial"
    if n < trial:
        return "control"
    saved = root / (stem + "-decision.json")
    if not saved.exists():
        folder = root / "labels" / f"{trial:06d}"
        if not (folder / "archive.json").is_file():
            return "control"
        spool = root / "spool" / f"{trial:06d}"
        manifest = json.loads((spool / "manifest.json").read_text())
        receipt = json.loads((folder / "receipt.json").read_text())
        mapping = spool / "requests.map"
        if (
            receipt["input_sha"] != manifest["sha256"]
            or hashlib.sha256(mapping.read_bytes()).hexdigest()
            != manifest["map_sha256"]
        ):
            raise ValueError("Canary input or request map disagrees with settled job")
        verdict = compare(
            lines(mapping), {x["id"]: x for x in lines(folder / "labels.jsonl")}
        )
        save(saved, {**verdict, "trial": trial, "input_sha": receipt["input_sha"]})
    result = json.loads(saved.read_text())
    if result["trial"] != trial:
        raise ValueError("Cache decision belongs to another trial")
    return "static" if result["use_static"] else "control"

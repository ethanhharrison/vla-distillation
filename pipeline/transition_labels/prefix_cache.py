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


RECHECK = "prefix-cache-flex-recheck-v2"


def use_static(mode, pack, index):
    if mode == "trial":
        return index % 10 == 0
    if mode == "recheck":
        return (index + pack) % 2 == 0
    if mode == "static-audited":
        return (index + pack) % 20 != 0
    if mode not in ("static", "control"):
        raise ValueError("Unknown cache policy")
    return mode == "static"


def recheck_mode(root, n):
    """Four new Flex packs; no additional calls, retries or changes to the visible prompt."""
    plan = root / (RECHECK + "-trial.json")
    if not plan.exists():
        if not (root / "flex" / "ENABLE_STATIC_RECHECK_V2").is_file():
            return None
        save(plan, {"first": n, "packs": 4, "size": 240})
    cfg = json.loads(plan.read_bytes())
    first = cfg["first"]
    if (
        cfg != {"first": first, "packs": 4, "size": 240}
        or not isinstance(first, int)
        or first < 0
    ):
        raise ValueError("Unrecognized cache recheck plan")
    if n < first:
        return None
    if n < first + 4:
        return "recheck"
    decision = root / (RECHECK + "-decision.json")
    if not decision.is_file():
        results = []
        for i in range(first, first + 4):
            folder = root / "labels" / f"{i:06d}"
            spool = root / "spool" / f"{i:06d}"
            if not (folder / "archive.json").is_file():
                return "control"
            manifest = json.loads((spool / "manifest.json").read_bytes())
            receipt = json.loads((folder / "receipt.json").read_bytes())
            if receipt["input_sha"] != manifest["sha256"]:
                raise ValueError("Cache recheck training receipt mismatch")
            mapping = spool / "requests.map"
            if (
                hashlib.sha256(mapping.read_bytes()).hexdigest()
                != manifest["map_sha256"]
            ):
                raise ValueError("Cache recheck request map mismatch")
            rows = list(lines(mapping))
            if manifest.get("transport") != "flex" or len(rows) != 240:
                results.append(
                    dict(
                        num=i,
                        sha=manifest["sha256"],
                        use_static=False,
                        reason="not a full Flex pack",
                    )
                )
                continue
            if any(
                (m["cache_group"] == "static") != use_static("recheck", i, j)
                for j, m in enumerate(rows)
            ):
                raise ValueError("Cache recheck assignment changed")
            info = compare(rows, {x["id"]: x for x in lines(folder / "labels.jsonl")})
            results.append(dict(num=i, sha=manifest["sha256"], **info))
        clean = all(
            x["use_static"] and all(y["valid"] == 120 for y in x["groups"].values())
            for x in results
        )
        # Each arm in each pack has 120 examples. Require a win in all four and
        # >=15% savings on input over all four; never infer it from output length.
        passed = clean and 100 * sum(
            x["groups"]["static"]["cost_nano"] for x in results
        ) <= 85 * sum(x["groups"]["control"]["cost_nano"] for x in results)
        save(decision, dict(first=first, use_static=bool(passed), packs=results))
    result = json.loads(decision.read_bytes())
    if result["first"] != first:
        raise ValueError("Cache decision references a different trial")
    return "static-audited" if result["use_static"] else "control"


def mode(root, n, route="batch"):
    if route == "flex":
        followup = recheck_mode(root, n)
        if followup is not None:
            return followup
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

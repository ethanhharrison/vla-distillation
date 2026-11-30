"""Prepare a held-out matched study of two independent transitions per Terra call."""

import argparse
import hashlib
import itertools
import json
import random
import sqlite3
from collections import Counter, defaultdict

from pathlib import Path

from pipeline.dense_description.imaging import DEFAULT_ROTATE_180_CAMERAS, process_image
from .budget import MAX_OUTPUT, MODEL, upper
from .common import atomic, digest, lines, save
from .data import SLOTS, SOURCES
from .jpeg_index import raw_pair
from .request import PROMPT, SCHEMA, Prompt, obj, turn, validate

NAME = "paired-quality-v1"
EXTRA = (
    "\nFor the final user turn, apply this same annotation procedure separately "
    "to TRANSITION A and TRANSITION B. Each starts a new, unrelated scene with its "
    "own four images. Never transfer an object, motion, outcome or camera direction "
    "between the transitions. Return the annotation for each under its named key."
)


def select(candidates):
    groups = defaultdict(list)
    for r in candidates:
        m = r["provenance"]
        quart = min(3, 4 * m["retained_start"] // m["eligible"])
        groups[r["source"], quart].append(r)
    chosen = {s: [] for s in SOURCES}
    orgs, seen = Counter(), set()
    for s in SOURCES:
        for q in range(4):
            for _ in range(4):
                pool = [
                    r for r in groups[s, q] if r["provenance"]["identity"] not in seen
                ]
                if not pool:
                    raise ValueError("Coverage insufficient for the fixed study design")
                r = min(
                    pool,
                    key=lambda r: (
                        orgs[s, r["provenance"]["org"]],
                        digest([NAME, r["id"]]),
                    ),
                )
                seen.add(r["provenance"]["identity"])
                orgs[s, r["provenance"]["org"]] += 1
                chosen[s].append(r)
        random.Random(digest([NAME, s])).shuffle(chosen[s])
    pairs = []
    for i, s in enumerate(SOURCES):
        left = chosen[s][:8]
        right = chosen[SOURCES[(i + 1) % 3]][8:]
        matched = next(
            (
                p
                for p in itertools.permutations(right)
                if all(
                    a["provenance"]["org"] != b["provenance"]["org"]
                    for a, b in zip(left, p, strict=True)
                )
            ),
            None,
        )
        if matched is None:
            raise ValueError("Cannot pair windows from distinct organizations")
        pairs.extend(zip(left, matched, strict=True))
    random.Random(digest([NAME, "pair-order"])).shuffle(pairs)
    return pairs


def materialize(out, db, r):
    sid = r["id"]
    m = r["provenance"]
    seq, cam, anchor, fold, v = db.execute(
        "SELECT seq,cam,a,fold,v FROM sample JOIN episode USING(k) WHERE sample.id=?",
        (sid,),
    ).fetchone()
    ep = json.loads(v)
    if (seq, cam, anchor, fold, ep["identity"]) != (
        r["seq"],
        m["shoulder"],
        m["retained_start"],
        "val",
        m["identity"],
    ):
        raise ValueError("Source window mismatch")
    start, end, imgs = raw_pair(ep["part"], ep, anchor, cam)
    if (start, end) != (m["native_start"], m["native_end"]):
        raise ValueError("Source endpoints changed")
    images = {}
    for slot, b, view in zip(SLOTS, imgs, [cam, "wrist_image"] * 2, strict=True):
        jpeg = process_image(b, view, DEFAULT_ROTATE_180_CAMERAS, 1.5)
        sha = hashlib.sha256(jpeg).hexdigest()
        if sha != m["jpeg_sha256"][slot]:
            raise ValueError("Student/teacher pixels changed")
        rel = f"images/{sid}/{slot}.jpg"
        atomic(out / rel, jpeg)
        images[slot] = {"sha256": sha, "path": rel}
    return {
        "id": sid,
        "identity": m["identity"],
        "source": r["source"],
        "fold": "val",
        "images": images,
        "provenance": m,
        "historical": r["label"],
        "response_id": r["response_id"],
    }


def body(prompt, out, members):
    if len(members) not in (1, 2) or len({x["identity"] for x in members}) != len(
        members
    ):
        raise ValueError("Expected independent study windows")
    if any(x["identity"] in prompt.identities or x["fold"] != "val" for x in members):
        raise ValueError("Study must use held-out non-support trajectories")
    b = prompt.body(out, members[0], MODEL)
    if len(members) == 2:
        content = []
        for key, row in zip("AB", members, strict=True):
            content.append({"type": "input_text", "text": "TRANSITION " + key})
            content.extend(turn(out, row)["content"])
        b["input"] = [*prompt.prefix, {"role": "user", "content": content}]
        b["instructions"] = PROMPT + EXTRA
        b["text"] = {
            "format": {
                "type": "json_schema",
                "name": "independent_transitions",
                "strict": True,
                "schema": obj({"A": SCHEMA, "B": SCHEMA}),
            }
        }
    b.update(service_tier="flex", max_output_tokens=len(members) * MAX_OUTPUT)
    return b


def decode(b, ids):
    if (
        b.get("model") != MODEL
        or b.get("service_tier") != "flex"
        or b.get("status") != "completed"
    ):
        raise ValueError("Not a completed, correctly priced Terra response")
    value = json.loads(
        "".join(
            p["text"]
            for x in b["output"]
            if x.get("type") == "message"
            for p in x["content"]
            if p.get("type") == "output_text"
        )
    )
    if len(ids) == 1:
        return {ids[0]: validate(value)}
    if len(ids) != 2 or not isinstance(value, dict) or set(value) != {"A", "B"}:
        raise ValueError("Missing or extra independent annotation")
    return {sid: validate(value[k]) for k, sid in zip("AB", ids, strict=True)}


def prepare(root, api):
    from PIL import Image

    out = root / "studies" / NAME
    out.mkdir(parents=True, exist_ok=True)
    if (out / "plan.json").exists():
        return json.loads((out / "plan.json").read_text())
    pick = out / "cases.json"
    if not pick.exists():
        c = []
        for f in sorted((root / "labels").glob("*/archive.json")):
            c.extend(
                r
                for r in lines(f.parent / "labels.jsonl")
                if r["fold"] == "val" and r.get("transport", "batch") == "flex"
            )
        selected = select(c)
        db = sqlite3.connect(
            f"file:{root}/catalog.sqlite?mode=ro&immutable=1", uri=True
        )
        try:
            cases = [[materialize(out, db, r) for r in pair] for pair in selected]
        finally:
            db.close()
        save(pick, cases)
    cases = json.loads(pick.read_text())
    fmap = json.loads((root / "support_api/files.json").read_text())
    prompt = Prompt(root / "support", file_ids=fmap)
    reqs = []
    bounds = {}
    for i, pair in enumerate(cases):
        for slot, members in (("a", pair[:1]), ("b", pair[1:]), ("pair", pair)):
            for m in members:
                for im in m["images"].values():
                    with Image.open(out / im["path"]) as img:
                        if img.size != (512, 288):
                            raise ValueError("Uncalibrated pilot geometry")
            key = f"{i:02d}-{slot}"
            b = body(prompt, out, members)
            size = len(members)
            if size not in bounds:
                payload = {
                    k: b[k]
                    for k in ("model", "instructions", "input", "reasoning", "text")
                }
                bounds[size] = (
                    128 + api.responses.input_tokens.count(**payload).input_tokens
                )
            sha = digest(b)
            save(out / "requests" / (key + ".json"), b)
            reqs.append(
                dict(
                    key=key,
                    ids=[m["id"] for m in members],
                    input_bound=bounds[size],
                    output_cap=b["max_output_tokens"],
                    sha=sha,
                )
            )
    # Interleave formats across the same provider conditions. Each window has a
    # fresh single control as well as its previously archived single annotation.
    random.Random(digest([NAME, "wire-order"])).shuffle(reqs)
    reserve = sum(2 * upper(r["input_bound"], r["output_cap"]) for r in reqs)
    if len(reqs) != 72 or not 0 < reserve <= 2_000_000_000:
        raise ValueError("Unapproved study size or budget")
    plan = dict(
        name=NAME,
        training=False,
        requests=reqs,
        reserved_nano=reserve,
        case_sha=digest(cases),
        protocol="two-vs-one-v1",
    )
    save(out / "plan.json", plan)
    return plan


if __name__ == "__main__":
    from openai import OpenAI

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    with OpenAI(max_retries=0, base_url="https://api.openai.com/v1") as api:
        result = prepare(a.root, api)
        print(
            "prepared",
            len(result["requests"]),
            "study requests; worst-case USD",
            result["reserved_nano"] / 1e9,
        )

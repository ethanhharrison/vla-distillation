"""Blind challenger identity per example and compare to the fixed Astra reference."""

import argparse
import json
import random
from pathlib import Path

from .common import digest, save
from .request import MODELS

CRITERIA = [
    "Current scene",
    "Gripper motion",
    "Object/scene change",
    "Terminal contact",
    "Per-view grounding",
]


def cases(folder):
    rows = json.loads((folder / "plan.json").read_text())
    by = {}
    for p in rows:
        r = json.loads((folder / (p["request_id"] + ".json")).read_text())
        if (p["id"], p["model"], p["request_id"]) != (
            r["id"],
            r["model"],
            r["request_id"],
        ):
            raise ValueError("Pilot mismatch")
        by.setdefault(r["id"], {})[r["model"]] = r
    if len(by) != 4 or any(set(d) != set(MODELS) for d in by.values()):
        raise ValueError("Incomplete pilot")
    return by


def key_for(sid):
    models = list(MODELS[1:])
    random.Random(digest(["pilot-blind-v1", sid])).shuffle(models)
    return dict(zip(("A", "B"), models, strict=True))


def reveal(folder, judgments):
    cases_by_id = cases(folder)
    notes = json.loads(judgments.read_text())
    if set(notes) != set(cases_by_id):
        raise ValueError("Score every pilot example")
    out = {}
    for sid, d in cases_by_id.items():
        j = notes[sid]
        key = key_for(sid)
        bymodel = {key[side]: j[side] for side in ("A", "B")}
        for v in bymodel.values():
            if len(v["scores"]) != len(CRITERIA) or any(
                type(k) is not int or k not in (0, 1, 2) for k in v["scores"]
            ):
                raise ValueError("Invalid scores")
        out[sid] = {
            "title": j["title"],
            "image_check": j["image_check"],
            "assessments": bymodel,
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--case")
    p.add_argument("--reveal", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.reveal:
        if not a.out:
            p.error("--out required with --reveal")
        save(a.out, reveal(a.results, a.reveal))
        return
    for sid, d in cases(a.results).items():
        if a.case and sid != a.case:
            continue
        for name, m in {"Astra reference": MODELS[0], **key_for(sid)}.items():
            print(sid, name)
            for section, part in d[m]["label"].items():
                print(
                    section + " | " + " | ".join(k + ": " + v for k, v in part.items())
                )


if __name__ == "__main__":
    main()

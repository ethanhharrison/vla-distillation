"""Create a secret-free worker environment from verified regional release receipts."""

import argparse
import hashlib
import json
import re
import shlex
from pathlib import Path
from pipeline.transition_labels.common import atomic, digest
from .example import REVISION

PREFIX = "gs://pranav-us-east5/droid_transition_terra_v1/"


def receipt(path, kind):
    r = json.loads(path.read_bytes())
    if r["kind"] != kind or r["revision"] != REVISION or not r["entries"]:
        raise ValueError(f"Wrong release: {path}")
    for ref in r["entries"].values():
        if not (
            ref["uri"].startswith(PREFIX)
            and int(ref["generation"]) > 0
            and re.fullmatch("[a-f0-9]{64}", ref["sha256"])
            and ref["size"] > 0
        ):
            raise ValueError("Unpinned or non-regional artifact")
    return r


def env(
    releases,
    phase,
    name,
    manifest,
    devices,
    slices,
    expert,
    tiles,
    remat,
    gdn,
    trace,
    numerics="router-f32",
):
    if (
        not re.fullmatch("[A-Za-z0-9_-]+", name)
        or devices not in (32, 64, 128, 256)
        or slices not in (1, 2)
        or devices % slices
    ):
        raise ValueError("Invalid run or topology")
    out = dict(
        PHASE=phase,
        RUN=name,
        DEVICES=devices,
        SLICES=slices,
        EXPERT=expert,
        TILES=tiles,
        REMAT=remat,
        GDN_KERNEL=gdn,
        NUMERICS=numerics,
        TRACE=int(trace),
    )

    def one(key, filename, kind):
        x = receipt(releases / (filename + ".json"), kind)
        if len(x["entries"]) != 1:
            raise ValueError(f"Expected one file in {filename}")
        ref = next(iter(x["entries"].values()))
        out[key + "_PATH"] = ref["uri"][len(PREFIX) :]
        out[key + "_SHA"] = ref["sha256"]

    for key, filename, kind in (
        ("RUNTIME", "runtime", "runtime"),
        ("CODE", "code", "code"),
        ("GOLD", "gold", "gold"),
        ("MANIFEST", manifest, "manifest"),
    ):
        one(key, filename, kind)
    t = releases / "tokenizer.json"
    x = receipt(t, "tokenizer")
    if set(x["entries"]) != {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "preprocessor_config.json",
    }:
        raise ValueError("Incomplete tokenizer release")
    out["TOKENIZER_MAP_PATH"] = "releases/" + digest(x) + ".json"
    out["TOKENIZER_MAP_SHA"] = hashlib.sha256(t.read_bytes()).hexdigest()
    expected = f"qwen/{REVISION}/scanned/0/"
    for filename, kind, keys in (
        ("weights", "weights", {"_METADATA", "manifest.ocdbt"}),
        (
            "weight-metadata",
            "weight-metadata",
            {"_CHECKPOINT_METADATA", "commit_success.txt"},
        ),
    ):
        refs = receipt(releases / (filename + ".json"), kind)["entries"]
        base = PREFIX + expected + ("items/" if kind == "weights" else "")
        if not keys <= refs.keys() or any(
            v["uri"] != base + k for k, v in refs.items()
        ):
            raise ValueError("Unverified initial state")
    if phase != "gold":
        one("GATE", "forward-gate", "gate")
    if phase == "train":
        if manifest == "qualification":
            raise ValueError("Production cannot use qualification dataset")
        one("BACKWARD", "backward-gate", "gate")
    return "".join(
        f"Q36_{k}={shlex.quote(str(v))}\n" for k, v in sorted(out.items())
    ).encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("releases", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--phase", choices=("gold", "qualify", "train"), required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--manifest", choices=("qualification", "final"), required=True)
    p.add_argument("--devices", type=int, required=True)
    p.add_argument("--slices", type=int, default=1)
    p.add_argument("--expert", type=int, default=8)
    p.add_argument("--tiles", type=int, default=2)
    p.add_argument("--remat", choices=("full", "minimal", "none"), default="full")
    p.add_argument("--gdn-kernel", choices=("jax", "tokamax"), default="jax")
    p.add_argument(
        "--numerics",
        choices=("native", "router-f32", "router-f32-highest", "dot-diagnostic"),
        default="router-f32",
    )
    p.add_argument("--trace", action="store_true")
    a = p.parse_args()
    atomic(
        a.out,
        env(
            a.releases,
            a.phase,
            a.name,
            a.manifest,
            a.devices,
            a.slices,
            a.expert,
            a.tiles,
            a.remat,
            a.gdn_kernel,
            a.trace,
            a.numerics,
        ),
    )

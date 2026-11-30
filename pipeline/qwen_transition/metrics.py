"""Berkeley-only W&B relay. Reads only the production run's small regional JSON metrics."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from google.cloud import storage
from google.oauth2.credentials import Credentials
from pipeline.transition_labels.common import atomic
from .release import PREFIX

HELPER = Path.home() / "bellman_restore/susiev2_coordination/bin/campaign_wandb.py"
ENTITY = "pranavatreya-uc-berkeley"
PROJECT = "droid-transition-annotation"
METRIC_NAME = re.compile(r"metrics_step_([0-9]+)_to_step_([0-9]+)\.txt")


def cloud_rows(name, cache):
    bucket, prefix = PREFIX[5:].split("/", 1)
    pref = prefix + f"training/{name}/metrics/"
    token = (
        subprocess.check_output(
            ["gcloud", "auth", "print-access-token"], stderr=subprocess.DEVNULL
        )
        .decode()
        .strip()
    )
    b = storage.Client(project="rail-tpus", credentials=Credentials(token)).get_bucket(
        bucket
    )
    if (b.location.upper(), b.location_type.lower()) != ("US-EAST5", "region"):
        raise ValueError("Unexpected metrics bucket")
    rows = {}
    covered = -1
    for blob in b.list_blobs(prefix=pref):
        match = METRIC_NAME.fullmatch(blob.name[len(pref) :])
        if not match:
            continue
        if not blob.size or blob.size > 25_000_000:
            raise ValueError("Unexpected metrics file size")
        dest = cache / (str(blob.generation) + "-" + Path(blob.name).name)
        if not dest.exists():
            atomic(
                dest,
                blob.download_as_bytes(
                    if_generation_match=int(blob.generation), checksum="crc32c"
                ),
            )
        for line in dest.read_text().splitlines():
            r = json.loads(line)
            step = int(r.pop("step"))
            if r.pop("run_name") != name:
                raise ValueError("Run-name mismatch in metrics")
            vals = {
                k: v
                for k, v in r.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            if not all(math.isfinite(v) for v in vals.values()):
                raise ValueError("Nonfinite production metric")
            for mode in (0, 1):
                group = {
                    k: v
                    for k, v in vals.items()
                    if k.startswith("evaluation/") == bool(mode)
                }
                if group:
                    rows.setdefault((step, mode), {}).update(group)
        covered = max(covered, int(match[2]))
    return rows, covered


def owner():
    spec = importlib.util.spec_from_file_location("berkeley_wandb_identity", HELPER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    key = mod.credential()
    if mod.ENTITY != ENTITY or mod.verify_identity(key) != "pranavatreya2":
        raise ValueError("Berkeley identity required")
    os.environ.update(
        WANDB_API_KEY=key,
        WANDB_BASE_URL="https://api.wandb.ai",
        WANDB_ENTITY=ENTITY,
        WANDB_MODE="online",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--period", type=int, default=120)
    a = p.parse_args()
    m = json.loads(a.manifest.read_text())
    if m["qualification_only"] or not re.fullmatch("q36-production-[a-z0-9-]+", a.name):
        raise ValueError("Production only")
    a.cache.mkdir(parents=True, exist_ok=True)
    run = None
    while True:
        rows, end = cloud_rows(a.name, a.cache)
        if rows and run is None:
            owner()
            import wandb

            run = wandb.init(
                project=PROJECT,
                entity=ENTITY,
                id=hashlib.sha256(a.name.encode()).hexdigest()[:14],
                name=a.name,
                resume="allow",
                dir=str(a.cache),
                save_code=False,
                config=dict(
                    model="Qwen/Qwen3.6-35B-A3B",
                    manifest_hash=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
                    batch_size=256,
                    epochs=2,
                    steps=m["steps"],
                    learning_rate=1e-5,
                    data_windows=m["windows"],
                    max_sequence_length=m["seq_len"],
                ),
            )
            run.define_metric("*", step_metric="optimizer_step")
            print("Verified Berkeley run:", run.url, flush=True)
        for (step, mode), values in sorted(rows.items()):
            # Hold back the most recent file: a late eval at the same train step
            # can be flushed in the next file. Explicit monotonically unique IDs resume safely.
            if end != m["steps"] - 1 and step > end - 10:
                continue
            ordinal = 2 * step + mode
            if ordinal >= run.step:
                run.log({"optimizer_step": step + 1, **values}, step=ordinal)
        if run and end == m["steps"] - 1:
            run.finish()
            break
        time.sleep(a.period)

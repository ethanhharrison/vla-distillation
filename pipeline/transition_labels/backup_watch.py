"""Lonesome-side supervisor: mint short-lived GCS credentials, back up labels, never inference."""

import argparse
import shlex
import subprocess
import time
from pathlib import Path

ROOT = "/raid/users/pranav/droid_transition_terra_v1"


def sync(dest):
    token = subprocess.check_output(
        ["gcloud", "auth", "print-access-token"], stderr=subprocess.DEVNULL, timeout=60
    )
    if not token.strip():
        raise RuntimeError("No GCS access token")
    remote = f"cd {ROOT}/code && {ROOT}/env/bin/python -m pipeline.transition_labels.archive {ROOT} --token-stdin"
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "markov", remote],
        input=token,
        timeout=1800,
        check=True,
    )
    del token
    online = (
        f'import sqlite3; a=sqlite3.connect("{ROOT}/budget.sqlite"); '
        f'b=sqlite3.connect("{ROOT}/budget.backup.sqlite"); a.backup(b); b.close(); a.close()'
    )
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "markov", "python3 -c " + shlex.quote(online)],
        check=True,
        timeout=60,
    )
    subprocess.run(
        [
            "rsync",
            "-aq",
            "--include=*/",
            "--include=labels.jsonl",
            "--include=errors.jsonl",
            "--include=receipt.json",
            "--include=metering.json",
            "--include=archive.json",
            "--exclude=*",
            f"markov:{ROOT}/labels/",
            str(dest / "labels") + "/",
        ],
        check=True,
        timeout=900,
    )
    subprocess.run(
        [
            "rsync",
            "-aq",
            f"markov:{ROOT}/budget.backup.sqlite",
            str(dest / "budget.sqlite"),
        ],
        check=True,
        timeout=60,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--once", action="store_true")
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            sync(a.dest)
        except (subprocess.SubprocessError, OSError) as exc:
            if a.once:
                raise
            print(
                "Backup failed (campus labels retained):",
                type(exc).__name__,
                flush=True,
            )
        if a.once:
            break
        time.sleep(240)

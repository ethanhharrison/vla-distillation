"""Operator-side finalization: wait for all paid rows/archives, freeze and publish once."""

import argparse
import shlex
import subprocess
import time
from pathlib import Path
from .release import receipt
from pipeline.transition_labels.backup_watch import ROOT


def remote(args, **kwargs):
    cmd = (
        "cd "
        + shlex.quote(ROOT + "/code")
        + " && "
        + shlex.join([ROOT + "/env/bin/python", *args])
    )
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "markov", cmd], check=True, **kwargs
    )


def finish(dest):
    status = """import json,sqlite3,sys;from pathlib import Path
from pipeline.transition_labels.budget import Ledger
from pipeline.transition_labels.funding import budget_exhausted
r=Path(sys.argv[1]);j=r/'campaign-stop.json'
if not j.exists() or json.loads(j.read_text())['reason']!='budget or catalog exhausted':print('waiting')
else:
 d=Ledger(r/'budget.sqlite');n,ok=d.db.execute('select count(*),count(settled) from jobs').fetchone()
 archived=sum(1 for _ in (r/'labels').glob('*/archive.json'))
 print('ready' if n==ok==archived and budget_exhausted(r,d) else 'waiting')"""
    if (
        remote(
            ["-c", status, ROOT], capture_output=True, text=True, timeout=90
        ).stdout.strip()
        != "ready"
    ):
        return False
    out = (
        remote(
            [
                "-m",
                "pipeline.qwen_transition.dataset",
                ROOT,
                "--tokenizer",
                ROOT + "/tokenizer",
            ],
            capture_output=True,
            text=True,
            timeout=7200,
        )
        .stdout.strip()
        .splitlines()[-1]
    )
    file = Path(out)
    if (
        file.parent != Path(ROOT) / "manifests"
        or file.suffix != ".json"
        or len(file.stem) != 64
    ):
        raise ValueError("Unexpected sealed path")
    token = subprocess.check_output(
        ["gcloud", "auth", "print-access-token"], stderr=subprocess.DEVNULL, timeout=60
    )
    remote(
        [
            "-m",
            "pipeline.qwen_transition.stage",
            "--kind",
            "manifest",
            str(file),
            "--record",
            ROOT + "/releases/final.json",
            "--tag",
            "final",
        ],
        input=token,
        timeout=600,
    )
    subprocess.run(
        [
            "rsync",
            "-a",
            "markov:" + ROOT + "/releases/final.json",
            str(dest / "final.json"),
        ],
        check=True,
    )
    receipt(dest / "final.json", "manifest")
    subprocess.run(
        ["rsync", "-a", "markov:" + str(file), str(dest / "final-manifest.json")],
        check=True,
    )
    print("Sealed:", file, flush=True)
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            if finish(a.dest):
                break
        except (subprocess.SubprocessError, OSError) as e:
            print("Retry finalization:", type(e).__name__, flush=True)
        time.sleep(180)

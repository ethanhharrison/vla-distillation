"""Offline integration check against an already materialized campus pilot on its data host.

python -m tests.verify_transition_audit is not required: run the file with PYTHONPATH=.
"""

import argparse
import collections
import struct
import tempfile
from pathlib import Path

from pipeline.transition_labels import data
from pipeline.transition_labels.common import lines
from pipeline.transition_labels.records import checksum


def check(root):
    rows = list(lines(root / "query_plan.jsonl")) + list(
        lines(root / "support_plan.jsonl")
    )
    expected = {
        r["id"]: r
        for name in ("support", "query")
        for r in lines(root / name / "samples.jsonl")
    }
    assert len(rows) == len(expected) == 6
    assert [r["id"] for r in data.support_plan(lines(root / "index.jsonl"))] == [
        r["id"] for r in lines(root / "support_plan.jsonl")
    ]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["source"]].append(r)
    with tempfile.TemporaryDirectory(dir=root) as d:
        tmp = Path(d)
        for source, group in by.items():
            path = tmp / (source + ".tfrecord")
            with path.open("wb") as out:
                for r in group:
                    buf = Path(r["ref"]["uri"]).read_bytes()
                    header = struct.pack("<Q", len(buf))
                    out.write(header + struct.pack("<I", checksum(header)))
                    out.write(buf)
                    out.write(struct.pack("<I", checksum(buf)))
            idx = list(lines(data.shard_index(dict(uri=str(path), source=source), tmp)))
            assert len(idx) == len(group) and idx[0]["offset"] == 0
            selected = []
            for a, r in zip(idx, group, strict=True):
                assert all(
                    a[k] == r[k]
                    for k in ("n", "identity", "cameras", "eligible", "keep_hash")
                )
                selected.append(
                    dict(a, anchor=r["anchor"], shoulder=r["shoulder"], id=r["id"])
                )
            for actual in data.extract_group(selected, tmp / "media-out"):
                previous = expected[actual["id"]]
                assert all(
                    actual[k] == previous[k]
                    for k in ("start_native", "end_native", "stopped_between", "images")
                )
    print("All 24 JPEGs and all six endpoint pairs match the checked TFRecord path")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_root", type=Path)
    check(parser.parse_args().pilot_root)

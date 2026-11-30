"""Read up to 24 planned examples back with the independent TensorFlow parser."""

import argparse
import json
import sqlite3
from pathlib import Path

import pyarrow.parquet as pq

from pipeline.dense_description.imaging import DEFAULT_ROTATE_180_CAMERAS, process_image
from .data import SLOTS, decode
from .records import next_record


def verify(catalog, pack):
    db = sqlite3.connect(f"file:{catalog}?mode=ro", uri=True)
    rows = pq.read_table(pack).to_pylist()
    checked = set()
    for item in rows[:12] + rows[-12:]:
        m = json.loads(item["provenance"])
        r = json.loads(
            db.execute(
                "SELECT v FROM episode WHERE identity=?", (m["identity"],)
            ).fetchone()[0]
        )
        with open(r["ref"]["uri"], "rb") as f:
            f.seek(m["offset"])
            features, meta, kept = decode(next_record(f), item["source"])
        assert meta["identity"] == m["identity"] and meta["keep_hash"] == m["keep_hash"]
        a = m["retained_start"]
        endpoints = (int(kept[a]), int(kept[a + 30]))
        assert endpoints == (m["native_start"], m["native_end"])
        for slot, cam, t in zip(
            SLOTS,
            [m["shoulder"], "wrist_image"] * 2,
            [endpoints[0]] * 2 + [endpoints[1]] * 2,
            strict=True,
        ):
            raw = features[cam].bytes_list.value[t]
            if process_image(raw, cam, DEFAULT_ROTATE_180_CAMERAS, 1.5) != item[slot]:
                raise ValueError("Pixels differ from pilot extractor: " + item["id"])
        checked.add(item["source"])
    assert checked == {"success", "failure", "roboarena"}
    print(
        "24 examples / 96 exact JPEGs match independent TF parser across all three sources."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog", type=Path)
    p.add_argument("pack", type=Path)
    a = p.parse_args()
    verify(a.catalog, a.pack)

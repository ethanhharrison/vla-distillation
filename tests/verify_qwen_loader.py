"""Run on campus with JAX_NUM_CPU_DEVICES=8, the four pilot records and local tokenizer.

Only the cloud download function is replaced. Uses the actual multidevice loader,
full B=256, exact tokenization, JPEGs, and device sharding. Writes no training data.
"""

import argparse
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from pipeline.qwen_transition import loader
from pipeline.qwen_transition.example import Tokens, canonical, pixels
from pipeline.transition_labels.common import lines
from pipeline.transition_labels.data import SLOTS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot", type=Path)
    p.add_argument("tokenizer", type=Path)
    a = p.parse_args()
    devices = jax.devices()
    if len(devices) != 8 or any(d.platform != "cpu" for d in devices):
        raise ValueError("Expected eight local CPU devices")
    mesh = jax.sharding.Mesh(np.array(devices), ("data",))
    spec = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    codec = Tokens(tok)
    labels = {
        r["id"]: canonical(r["label"])
        for p in (a.pilot / "results").glob("tr*.json")
        if (r := json.loads(p.read_text()))["model"] == "gpt-6.1-terra"
    }
    rows = []
    for i, item in enumerate(lines(a.pilot / "query/samples.jsonl")):
        rows.append(
            dict(
                id=item["id"],
                fold="train" if i < 2 else "val",
                answer=labels[item["id"]],
                **{
                    k: (a.pilot / "query" / item["images"][k]["path"]).read_bytes()
                    for k in SLOTS
                },
            )
        )
    assert len(rows) == 4
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        manifest = {"files": {}}
        for f in ("train", "val"):
            part = [r for r in rows if r["fold"] == f]
            dest = root / (f + ".parquet")
            pq.write_table(pa.Table.from_pylist(part), dest)
            manifest["files"][f] = [dict(n=len(part), path=str(dest))]
        with patch.object(loader, "cached", lambda ref, _: ref["path"]):
            for f in ("train", "val"):
                part = [r for r in rows if r["fold"] == f]
                truth = {tuple(codec.target_ids(r["answer"])): pixels(r) for r in part}
                batches = loader.Batches(manifest, tok, root, mesh, spec, f, 1152)

                def observed():
                    ids = []
                    for b in batches:
                        assert len(b["images"].addressable_shards) == 8
                        t, mask = map(
                            np.asarray, (b["targets"], b["targets_segmentation"])
                        )
                        for lane in np.where(mask.any(axis=1))[0]:
                            key = tuple(t[lane][mask[lane].astype(bool)])
                            np.testing.assert_array_equal(
                                np.asarray(b["images"][int(lane)]), truth[key]
                            )
                            ids.append(key)
                    return ids

                order = observed()
                if f == "train":
                    assert (
                        set(order[:2]) == set(order[2:]) == set(truth)
                        and len(order) == 4
                    )
                    batches.seek(2)
                    assert observed() == order[2:]
                else:
                    assert len(order) == 2 and set(order) == set(truth)
                    batches.reset()
                    assert observed() == order
                batches.pool.shutdown()
                batches.prefetch.shutdown()
    print(
        "Passed: four real records, 8 devices, B=256, 2 exact epochs, restart, validation reset, all pixel and label spans"
    )


if __name__ == "__main__":
    main()

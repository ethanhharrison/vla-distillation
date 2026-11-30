import base64
import hashlib
import io
import json
import struct
from collections import Counter
from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image

from pipeline.transition_labels import batch, data, records, request
from pipeline.transition_labels.common import digest, lines, save, save_lines


@pytest.mark.parametrize("source", ["success", "failure"])
def test_remove_intermediate_stops(source):
    v = np.zeros((47, 7), np.float32)
    v[:, 0] = 0.032
    v[5:17, 0] = 0.031
    v[5:17, 4] = 1
    k = data.retained(source, len(v), v)
    assert k.tolist() == [*range(5), *range(17, 47)] and k[30] == 42
    assert (
        data.meta(
            source,
            {"wrist_image": 47, data.SHOULDERS[0]: 47, data.SHOULDERS[1]: 17},
            "episode",
            "",
            v,
        )["eligible"]
        == 5
    )
    assert (
        data.meta(
            source, {"wrist_image": 30, data.SHOULDERS[0]: 30}, "episode", "", v[:30]
        )
        is None
    )
    with pytest.raises(ValueError):
        data.retained(source, len(v), None)
    v[15, 0] = np.nan
    with pytest.raises(ValueError):
        data.retained(source, len(v), v)


def test_roboarena_does_not_filter_or_require_motion():
    for v in (None, np.zeros((40, 7)), np.full((40, 7), np.nan)):
        assert data.retained("roboarena", 40, v).tolist() == list(range(40))
    assert data.meta(
        "roboarena", {"wrist_image": 40, data.SHOULDERS[1]: 40}, "a", "", None
    )["cameras"] == [data.SHOULDERS[1]]
    assert (
        data.meta(
            "roboarena", {"wrist_image": 40, data.SHOULDERS[1]: 10}, "a", "", None
        )
        is None
    )


@pytest.mark.parametrize("mode", ["balanced", "trajectory", "window"])
def test_sampler(mode):
    rows = [
        dict(
            identity=f"{s}-{n}",
            source=s,
            cameras=list(data.SHOULDERS),
            keep_hash=f"{n}",
            eligible=3,
        )
        for s in data.SOURCES
        for n in range(5)
    ]
    total = 33
    extra = rows[0]["identity"]
    plan = data.choose(rows, total, 192, mode, [extra])
    assert plan == data.choose([*reversed(rows), rows[-1]], total, 192, mode, [extra])
    assert extra not in {p["identity"] for p in plan}
    assert len({(p["identity"], p["anchor"]) for p in plan}) == len(plan)
    assert all(0 <= p["anchor"] < 3 for p in plan) and {
        p["shoulder"] for p in plan
    } == set(data.SHOULDERS)
    if mode == "balanced":
        assert list(Counter(p["source"] for p in plan).values()) == [11] * 3
    small = data.choose(rows, 9, 3, mode)
    if mode != "window":
        assert len({r["identity"] for r in small}) == 9
    with pytest.raises(ValueError):
        data.choose(rows, 46, 3, mode)


def test_regional_guard(monkeypatch):
    records.validate_location("us-west1", "US-WEST1", "region")
    for location, kind in [
        ("US-WEST4", "region"),
        ("US", "multi-region"),
        ("NAM4", "dual-region"),
    ]:
        with pytest.raises(ValueError):
            records.validate_location("us-west1", location, kind)
    for u in (
        "gs:/foo/bar",
        "https://example.org/r",
        "/gcs/bucket/droid",
        "/mnt/gcs/bucket/droid",
    ):
        with pytest.raises(ValueError):
            records.local_path(u)
    for gen in (0, -1):
        with pytest.raises(ValueError):
            records.reader({"uri": "gs://private/file", "generation": gen})
    records.worker_region.cache_clear()

    def fail(*a, **kw):
        raise OSError("no metadata")

    monkeypatch.setattr(
        records.urllib.request, "build_opener", lambda *a: NS(open=fail)
    )
    with pytest.raises(RuntimeError):
        records.worker_region()

    def bucket(name):
        return NS(
            blob=lambda key, generation: NS(
                open=lambda mode, **kw: (
                    name,
                    key,
                    generation,
                    kw["if_generation_match"],
                )
            )
        )

    monkeypatch.setattr(records, "checked_bucket", bucket)
    assert records.reader(
        {"uri": "gs://local-bucket/private/file", "generation": "35"}
    ) == ("local-bucket", "private/file", 35, 35)


def test_record_framing_and_damage():
    def encode(b):
        n = struct.pack("<Q", len(b))
        return (
            n
            + struct.pack("<I", records.checksum(n))
            + b
            + struct.pack("<I", records.checksum(b))
        )

    raw = encode(b"abc")
    f = io.BytesIO(raw + encode(b"defg"))
    assert [records.next_record(f), records.next_record(f), records.next_record(f)] == [
        b"abc",
        b"defg",
        None,
    ]
    for fault in (raw[:6], raw[:-1], raw[:12] + b"X" + raw[13:], b"\xff" + raw[1:]):
        with pytest.raises(ValueError):
            records.next_record(io.BytesIO(fault))


@pytest.fixture
def packages(tmp_path):
    q, s = (tmp_path / n for n in ("query", "support"))
    q.mkdir()
    s.mkdir()
    support_ids = list(json.loads(request.ANSWERS.read_text()))

    def rows(root, ids, base):
        rows = []
        for j, key in enumerate(ids):
            row = dict(
                id=key,
                identity=f"LEAK: {key}",
                source="LEAK: split",
                instruction="LEAK: task",
                images={},
            )
            for i, slot in enumerate(data.SLOTS):
                # Deliberately give the first two query episodes identical pixels.
                g = j if root == s or j > 1 else 0
                f = io.BytesIO()
                Image.new("RGB", (20, 12), (base + i * 8, 20 + g * 25, 50)).save(
                    f, "JPEG"
                )
                b = f.getvalue()
                path = root / f"{key}-{slot}.jpg"
                path.write_bytes(b)
                row["images"][slot] = {
                    "path": path.name,
                    "sha256": hashlib.sha256(b).hexdigest(),
                }
            rows.append(row)
        save_lines(root / "samples.jsonl", rows)
        return rows

    return q, s, rows(q, ["q1", "q2", "q3", "q4"], 10), rows(s, support_ids, 100)


def test_request_allowlist(packages):
    q, s, rows, support = packages
    prompt = request.Prompt(s)
    bodies = [prompt.body(q, rows[0], m) for m in request.MODELS]
    assert (
        len({digest({k: v for k, v in b.items() if k != "model"}) for b in bodies}) == 1
    )
    b = bodies[0]
    assert "LEAK" not in json.dumps(b)
    assert len(b["input"]) == 5
    assert (
        b["reasoning"] == {"effort": "low"}
        and b["store"] is False
        and b["text"]["format"]["strict"]
    )
    assert list(b["text"]["format"]["schema"]["properties"]) == [
        "current_scene",
        "delta",
    ]
    for turn, row in zip(b["input"][::2], [*support, rows[0]], strict=True):
        photos = turn["content"][1::2]
        names = turn["content"][::2]
        for name, im, slot in zip(names, photos, data.SLOTS, strict=True):
            assert (
                name["text"] == slot.replace("_", " ").upper()
                and im["detail"] == "high"
            )
            assert (
                hashlib.sha256(
                    base64.b64decode(im["image_url"].split(",", 1)[1])
                ).hexdigest()
                == row["images"][slot]["sha256"]
            )
    with pytest.raises(ValueError):
        prompt.body(
            q, dict(rows[0], identity=support[0]["identity"]), request.MODELS[0]
        )
    (q / rows[0]["images"][data.SLOTS[0]]["path"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="hash mismatch"):
        prompt.body(q, rows[0], request.MODELS[0])


def test_optional_support_reuse(packages, tmp_path):
    q, s, rows, _ = packages
    calls = []

    class Files:
        def create(self, *, purpose, file):
            assert (
                purpose == "vision"
                and file[2] == "image/jpeg"
                and hashlib.sha256(file[1]).hexdigest() + ".jpg" == file[0]
            )
            calls.append(file[0])
            return NS(id="file-" + file[0][:12])

    api = NS(files=Files())
    mapfile = tmp_path / "private" / "mapping.json"
    file_ids = batch.stage_support(api, s, mapfile)
    assert len(calls) == 8
    assert batch.stage_support(api, s, mapfile) == file_ids and len(calls) == 8
    b = request.Prompt(s, file_ids=file_ids).body(q, rows[0], request.MODELS[-1])
    assert all(
        "file_id" in im for turn in b["input"][:4:2] for im in turn["content"][1::2]
    )
    assert all("image_url" in im for im in b["input"][-1]["content"][1::2])


def test_batch_build_reconcile(packages, tmp_path):
    q, s, rows, _ = packages
    root = tmp_path / "spool"
    with pytest.raises(ValueError, match="ceiling"):
        batch.build(q, s, root, request.MODELS[-1], 3)
    with pytest.raises(ValueError, match="size limit"):
        batch.build(q, s, root, request.MODELS[-1], 4, max_bytes=50)
    batch.build(q, s, root, request.MODELS[-1], 4, per_file=3)
    m = json.loads((root / "manifest.json").read_text())
    assert [c["count"] for c in m["chunks"]] == [3, 1]
    c = m["chunks"][0]
    path = batch.validate_chunk(root, c)
    assert c["bytes"] == path.stat().st_size
    ids = [r["custom_id"] for r in lines(path)]
    assert len(set(ids)) == 3
    label = next(iter(json.loads(request.ANSWERS.read_text()).values()))
    resp = {
        "status": "completed",
        "model": "terra",
        "id": "resp-test",
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": json.dumps(label)}],
            }
        ],
    }
    records = [
        {"custom_id": ids[1], "response": {"status_code": 200, "body": resp}},
        {"custom_id": ids[0], "error": {"code": "failed"}},
    ]
    j = NS(status="expired")
    assert batch.reconcile(root, c, j, records) == (1, 2)
    dest = root / "collected" / c["sha256"]
    assert [v["id"] for v in lines(dest / "labels.jsonl")] == ["q2"]
    assert {v["id"]: v["reason"] for v in lines(dest / "errors.jsonl")} == {
        "q1": "failed",
        "q3": "missing:expired",
    }
    with pytest.raises(ValueError, match="duplicate"):
        batch.reconcile(root, c, j, records + records)
    path.with_suffix(".map").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="mapping"):
        batch.validate_chunk(root, c)


def test_batch_submit_resumption(packages, tmp_path):
    q, s, *_ = packages
    root = tmp_path / "spool"
    batch.build(q, s, root, request.MODELS[-1], 4, per_file=1)
    uploads = []
    jobs = {}

    def upload(*, file, purpose):
        assert purpose == "batch"
        uploads.append(file.name)
        return NS(id=f"file-{len(uploads)}")

    def create(**kw):
        assert kw["endpoint"] == "/v1/responses" and kw["extra_headers"][
            "Idempotency-Key"
        ].startswith("transition-")
        job = NS(
            id=f"batch-{len(jobs)}",
            input_file_id=kw["input_file_id"],
            status="in_progress",
            metadata=kw["metadata"],
        )
        jobs[job.id] = job
        return job

    api = NS(
        files=NS(create=upload),
        batches=NS(
            create=create, retrieve=jobs.__getitem__, list=lambda limit: jobs.values()
        ),
    )
    batch.submit(api, root, 4, 1, 1)
    batch.submit(api, root, 4, 1, 1)
    assert len(jobs) == len(uploads) == 1
    c = json.loads((root / "manifest.json").read_text())["chunks"][0]
    p = batch.receipt_path(root, c)
    r = json.loads(p.read_text())
    r.pop("batch_id")
    save(p, r)
    batch.submit_one(api, root, c)
    assert len(jobs) == len(uploads) == 1
    assert json.loads(p.read_text())["batch_id"] == "batch-0"
    jobs["batch-0"].status = "completed"
    batch.submit(api, root, 4, 1, 1)
    assert len(jobs) == len(uploads) == 2
    r.pop("status", None)
    r["file_id"] = "lost"
    save(p, r)
    with pytest.raises(RuntimeError, match="Unresolved"):
        batch.submit_one(api, root, c)

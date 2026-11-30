import tempfile
import unittest
from pathlib import Path

from pipeline.transition_labels.budget import (
    CAP,
    MARGIN,
    MAX_OUTPUT,
    Ledger,
    NoRoom,
    charge,
    upper,
)
from pipeline.transition_labels.corpus import schedule
from pipeline.transition_labels.metering import unused


class SpendingTest(unittest.TestCase):
    def test_paginated_poll_is_read_only_and_only_matches_our_batch_ids(self):
        from types import SimpleNamespace as NS
        from pipeline.transition_labels.campaign import StatusPages

        requests = []

        class Batches:
            def list(self, *, limit):
                requests.append(limit)
                return iter(
                    [
                        NS(id=k, status="in_progress")
                        for k in ["other", *map(str, range(60))]
                    ]
                )

        api = NS(batches=Batches())
        owned = set(map(str, range(50)))
        p = StatusPages()
        self.assertEqual(set(p.refresh(api, owned, 100)), owned)
        self.assertEqual(set(p.refresh(api, owned, 151)), owned)
        self.assertEqual(p.refresh(api, {"one"}, 155), {})
        self.assertEqual(set(p.refresh(api, owned, 160)), owned)
        self.assertEqual(requests, [100, 100])

    def test_only_runnable_and_not_yet_installed_work_counts(self):
        import sqlite3
        from pipeline.transition_labels.funding import available_rows

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sp = root / "spool/000007"
            sp.mkdir(parents=True)
            con = sqlite3.connect(sp / "flex-attempts.sqlite")
            con.execute("create table items(state text, ready real)")
            con.executemany(
                "insert into items values (?,?)",
                [
                    ("ready", 10),
                    ("ready", 90),
                    ("ready", 10),
                    ("intent", 0),
                    ("done", 0),
                ],
            )
            con.commit()
            con.close()
            self.assertEqual(available_rows(root, [(7, 5), (8, 240)], 20), 242)
            self.assertEqual(available_rows(root, [(7, 5)], 100), 3)
            with self.assertRaises(ValueError):
                available_rows(root, [(7, 4)], 20)

    def test_tail_funding_does_not_spend_reserved_money_or_prevent_final_file(self):
        from pipeline.transition_labels.funding import routes

        b = 240 * upper(5000)
        self.assertEqual(
            routes(3, 48, 48, 200 * b, True, ready=90, rate=1400),
            ["flex"] * 6 + ["batch"] * 3,
        )
        self.assertEqual(
            routes(3, 48, 48, 200 * b, True, ready=2801, rate=1400), ["batch"] * 3
        )
        self.assertEqual(routes(3, 48, 128, 200 * b, True, ready=0), ["batch"] * 3)
        self.assertEqual(routes(3, 40, 40, 5 * b, True, ready=0), ["flex"] * 2)
        self.assertEqual(routes(1, 10, 0, 10000, False, ready=0), ["batch"])
        self.assertEqual(routes(0, 48, 48, 200 * b, True), [])

    def test_idle_direct_capacity_does_not_throttle_batch(self):
        from pipeline.transition_labels.campaign import batch_headroom

        self.assertGreaterEqual(batch_headroom(100, 680), 720)
        self.assertEqual(batch_headroom(650, 680), 240)
        self.assertEqual(batch_headroom(0, 0), 920)

    def test_only_reproducible_inputs_can_be_released_from_scratch(self):
        from pipeline.transition_labels import spool_io
        from pipeline.transition_labels.common import save

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            scratch = root / "private"
            scratch.mkdir(mode=0o700)
            save(root / "spool-scratch.json", dict(start=10, directory=str(scratch)))
            self.assertIsNone(spool_io.target(root, 9))
            target = spool_io.target(root, 10)
            p = root / "requests.jsonl"
            tmp = scratch / "new"
            tmp.write_bytes(b"private")
            spool_io.install(tmp, p, target)
            self.assertEqual(p.read_bytes(), b"private")
            wrong = root / "unrelated"
            wrong.write_bytes(b"mine")
            p.unlink()
            p.symlink_to(wrong)
            with self.assertRaises(ValueError):
                spool_io.release(root, 10, p)
            self.assertTrue(wrong.is_file())
            self.assertTrue(target.is_file())
            p.unlink()
            p.symlink_to(target)
            spool_io.release(root, 10, p)
            self.assertFalse(target.exists())
            self.assertFalse(p.is_symlink())
            a = spool_io.target(root, 10, image_pack=True)
            self.assertNotEqual(target, a)
            tmp.write_bytes(b"images")
            spool_io.install(tmp, p, a)
            with self.assertRaises(ValueError):
                spool_io.release(root, 10, p)
            spool_io.release(root, 10, p, image_pack=True)
            self.assertFalse(a.exists())

    def test_explicit_cache_changes_only_the_fixed_support_image_metadata(self):
        import copy
        from pipeline.transition_labels.prefix_cache import static_hint

        turns = [
            {"role": "user", "content": [{"type": "input_image", "file_id": "file-a"}]},
            {"role": "assistant", "content": "answer A"},
            {"role": "user", "content": [{"type": "input_image", "file_id": "file-b"}]},
            {"role": "assistant", "content": "answer B"},
            {"role": "user", "content": [{"type": "input_image", "image_url": "test"}]},
        ]
        raw = {"input": turns}
        original = copy.deepcopy(raw)
        marked = static_hint(raw)
        self.assertEqual(marked.pop("prompt_cache_options"), {"mode": "explicit"})
        self.assertEqual(
            marked["input"][2]["content"][0].pop("prompt_cache_breakpoint"),
            {"mode": "explicit"},
        )
        self.assertEqual(original, raw)
        self.assertEqual(raw, marked)

    def test_static_cache_rollout_requires_measured_savings_and_all_rows(self):
        from pipeline.transition_labels.prefix_cache import compare

        rows, labels = [], {}
        for i in range(24):
            static = i % 2 == 0
            rows.append(
                dict(
                    sample_id=str(i),
                    input_bound=3000,
                    cache_group="static" if static else "control",
                )
            )
            labels[str(i)] = {
                "usage": dict(
                    input_tokens=2946,
                    output_tokens=203,
                    input_tokens_details=dict(
                        cached_tokens=1800 if static else 0,
                        cache_write_tokens=0,
                        cache_write_tokens_details={},
                    ),
                )
            }
        self.assertTrue(compare(rows, labels)["use_static"])
        labels["0"]["usage"]["input_tokens"] -= 1
        self.assertFalse(compare(rows, labels)["use_static"])
        labels["0"]["usage"]["input_tokens"] += 1
        for label in labels.values():
            label["usage"]["input_tokens_details"]["cached_tokens"] = 0
        self.assertFalse(compare(rows, labels)["use_static"])
        del labels["1"]
        self.assertFalse(compare(rows, labels)["use_static"])

    def test_long_running_jobs_do_not_saturate_the_status_endpoint(self):
        from unittest.mock import patch
        from pipeline.transition_labels.campaign import poll_snapshot

        cache, calls = {}, []

        def poll(n):
            calls.append(n)
            return {1: "in_progress", 2: "ready", 3: "settled"}[n]

        with patch("time.monotonic", return_value=99):
            self.assertEqual(
                poll_snapshot([2, 1], poll, 1, cache), ["ready", "in_progress"]
            )
        with patch("time.monotonic", return_value=100):
            self.assertEqual(
                poll_snapshot([1, 2, 3], poll, 1, cache),
                ["in_progress", "ready", "settled"],
            )
        self.assertEqual(calls, [2, 1, 2, 3])
        with patch("time.monotonic", return_value=220):
            self.assertEqual(poll_snapshot([1], poll, 1, cache), ["in_progress"])
        self.assertEqual(calls[-1], 1)

    def test_archived_input_release_is_out_of_order_and_identity_checked(self):
        from types import SimpleNamespace
        from pipeline.transition_labels.campaign import release_archived_inputs
        from pipeline.transition_labels.common import save

        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            ledger = Ledger(r / "db")
            removed = []
            api = SimpleNamespace(files=SimpleNamespace(delete=removed.append))
            for n in range(3):
                sha = str(n) * 64
                ledger.reserve(n, sha, 2, 100)
                if not n:
                    continue
                ledger.settle(n, sha, 10, 1)
                folder = r / "labels" / f"{n:06d}"
                spool = r / "spool" / f"{n:06d}"
                save(folder / "archive.json", dict(num=n, valid=1))
                save(spool / "manifest.json", dict(sha256=sha))
                save(
                    spool / "jobs" / (sha + ".json"),
                    dict(batch_id=str(n), file_id="file" + str(n)),
                )
                save(
                    folder / "receipt.json",
                    dict(
                        input_sha=sha,
                        job=dict(
                            id=str(n), input_file_id="file1" if n == 1 else "unrelated"
                        ),
                    ),
                )
            seen = set()
            for _ in range(2):
                with self.assertRaises(ValueError):
                    release_archived_inputs(r, ledger, api, seen)
            self.assertEqual(seen, {1})
            self.assertEqual(removed, ["file1"])

    def test_slow_accepted_batches_expand_backlog_but_not_admission_rate(self):
        import os
        import time
        from pipeline.transition_labels.campaign import pace

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ledger = Ledger(root / "db")
            self.assertEqual(pace(root, ledger, 40, 65), (6, 1))
            then = time.time() - 1800
            os.utime(root / "paced-start.json", (then, then))
            self.assertEqual(pace(root, ledger, 40, 65), (6, 1))
            ledger.db.executemany(
                "INSERT INTO progress VALUES (?,80,0)", [(0,), (1,), (2,)]
            )
            (root / "last-admission.json").touch()
            self.assertEqual(pace(root, ledger, 40, 65), (40, 0))
            ledger.db.executemany(
                "INSERT INTO progress VALUES (?,80,0)", [(3,), (4,), (5,)]
            )
            os.utime(root / "paced-start.json", (then - 3600, then - 3600))
            self.assertEqual(pace(root, ledger, 80, 65), (80, 0))
            ledger.db.executemany(
                "INSERT INTO progress VALUES (?,100,0)", [(i,) for i in range(6, 12)]
            )
            earlier = time.time() - 3 * 3600
            os.utime(root / "paced-start.json", (earlier, earlier))
            self.assertEqual(pace(root, ledger, 240, 65), (160, 0))
            os.utime(root / "deep-queue-start.json", (earlier, earlier))
            self.assertEqual(pace(root, ledger, 240, 65), (240, 0))
            self.assertEqual(pace(root, ledger, 100, 65), (100, 0))
            ledger.db.execute("UPDATE progress SET failed=40 WHERE num=1")
            self.assertEqual(pace(root, ledger, 40, 65), (3, 0))
            self.assertEqual(pace(root, ledger, 240, 65), (3, 0))

    def test_release_requires_independent_meter_and_explicit_rejection(self):
        rows = [
            dict(
                custom_id="a",
                response=dict(
                    status_code=200,
                    body=dict(
                        status="completed", usage=dict(input_tokens=7, output_tokens=3)
                    ),
                ),
            ),
            dict(
                custom_id="b",
                response=dict(
                    status_code=429, body=dict(error=dict(code="rate_limit_exceeded"))
                ),
            ),
        ]
        job = dict(
            id="b1",
            status="completed",
            request_counts=dict(completed=1, failed=1, total=2),
            usage=dict(input_tokens=7, output_tokens=3, total_tokens=10),
        )
        self.assertEqual(
            unused(rows, {"a": 11, "b": 13}, job)["released_nano"], upper(13)
        )
        self.assertIsNone(
            unused(
                rows,
                {"a": 11, "b": 13},
                {
                    **job,
                    "usage": {
                        "input_tokens": 9,
                        "output_tokens": 3,
                        "total_tokens": 12,
                    },
                },
            )
        )
        rows[1]["response"]["status_code"] = 500
        self.assertIsNone(unused(rows, {"a": 11, "b": 13}, job))
        with tempfile.TemporaryDirectory() as d:
            db = Ledger(Path(d) / "db")
            db.reserve(0, "aaa", 2, 900)
            db.settle(0, "aaa", 850, 1)
            for _ in range(2):
                db.release_proven(0, "aaa", 850, 10, "a" * 64)
            self.assertEqual(db.committed(), 840)
            self.assertEqual(db.recently_finished(65), 1)
            with self.assertRaises(ValueError):
                db.release_proven(0, "aaa", 850, 11, "b" * 64)

    def test_exact_and_unknown_usage(self):
        usage = dict(
            input_tokens=2946,
            output_tokens=291,
            input_tokens_details={
                "cached_tokens": 100,
                "cache_write_tokens": 200,
                "cache_write_tokens_details": {
                    "ttl_30m_tokens": 150,
                    "ttl_12h_tokens": 50,
                },
            },
        )
        self.assertEqual(
            charge(usage, 3100),
            2646 * 500 + 100 * 25 + 150 * 625 + 50 * 1250 + 291 * 2500,
        )
        self.assertEqual(charge(None, 3100), upper(3100))
        with self.assertRaises(ValueError):
            charge({**usage, "output_tokens": MAX_OUTPUT + 1}, 3100)
        with self.assertRaises(ValueError):
            charge(usage, 2800)

    def test_restart_and_concurrent_reservations(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "budget.sqlite"
            a, b = Ledger(path), Ledger(path)
            a.reserve(0, "abc", 1, CAP - MARGIN - 12)
            b.reserve(0, "abc", 1, CAP - MARGIN - 12)
            with self.assertRaises(NoRoom):
                b.reserve(1, "def", 1, 13)
            a.settle(0, "abc", 100, 1)
            b.settle(0, "abc", 100, 1)
            b.reserve(1, "def", 1, 13)
            self.assertEqual(a.committed(), 113)
            with self.assertRaises(ValueError):
                a.settle(0, "abc", 99, 1)

    def test_source_balanced_and_epochs_before_repeats(self):
        rows = [
            dict(
                identity=s + str(i),
                eligible=4,
                cameras=["a", "b"],
                source=s,
                keep_hash="x",
            )
            for i in range(5)
            for s in ("success", "failure", "roboarena")
        ]
        entries = list(schedule(rows, 60))
        self.assertEqual(len({(r["identity"], a) for r, a, _, _ in entries}), 60)
        for start in range(0, 60, 15):
            self.assertEqual(
                len({r["identity"] for r, *_ in entries[start : start + 15]}), 15
            )
        self.assertEqual(entries, list(schedule(rows, 60)))


if __name__ == "__main__":
    unittest.main()

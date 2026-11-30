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
            ledger.db.execute("UPDATE progress SET failed=40 WHERE num=1")
            self.assertEqual(pace(root, ledger, 40, 65), (3, 0))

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

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from pipeline.transition_labels import batch
from pipeline.transition_labels.budget import MAX_OUTPUT, MODEL, Ledger, charge, upper
from pipeline.transition_labels.common import lines, save, save_lines
from pipeline.transition_labels.corpus import packs_path
from pipeline.transition_labels.flex import Controller, Pack, failure, reset_seconds
from pipeline.transition_labels.rate_probe import (
    Pacer,
    Probe,
    STAGES,
    SHAPES,
    choose,
    choose_shape,
)
from pipeline.transition_labels.request import FIELDS


def response(rid, tier="flex"):
    label = {key: {k: "visible robot" for k in keys} for key, keys in FIELDS.items()}
    body = dict(
        id="resp_" + rid,
        model=MODEL,
        status="completed",
        service_tier=tier,
        usage={
            "input_tokens": 9,
            "output_tokens": 4,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        },
        output=[
            dict(
                type="message",
                content=[dict(type="output_text", text=json.dumps(label))],
            )
        ],
    )
    return dict(
        custom_id=rid,
        attempts=1,
        disposition="response",
        response=dict(status_code=200, body=body),
    )


class DirectTest(unittest.TestCase):
    def test_pacer_bounds_bursts_and_uses_only_actual_dispatches(self):
        p = Pacer()
        self.assertEqual(p.allowance(0, 1200, False, 100), 100)
        self.assertEqual(p.allowance(1, 1200, True, 100), 9)
        p.used(6, True)
        self.assertEqual(p.allowance(1, 1200, True, 2), 2)
        self.assertEqual(p.allowance(1.1, 1200, True, 100), 5)
        p.used(5, True)
        self.assertEqual(p.allowance(600, 1200, True, 100), 9)
        with self.assertRaises(ValueError):
            p.used(10, True)
        self.assertEqual(p.allowance(600, 1200, False, 88), 88)
        self.assertEqual(p.allowance(600, 1200, True, 100), 0)
        rows = [
            dict(limit=s, seconds=60, valid=500 + 100 * s, errors=400) for s in SHAPES
        ]
        self.assertEqual(choose_shape(rows)["selected"], 1)
        self.assertEqual(
            choose_shape([{**r, "valid": 500} for r in rows])["selected"], 0
        )

    def test_rate_probe_compares_valid_completions_and_survives_restart(self):
        rows = [
            dict(limit=r, seconds=60, valid=300 + 50 * (r == 1200), errors=800)
            for r in STAGES
        ]
        self.assertEqual(choose(rows)["selected"], 1200)
        self.assertEqual(choose([{**s, "valid": 300} for s in rows])["selected"], 900)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            probe = Probe(root)
            (root / "ALLOW_RATE_PROBE").touch()
            probe.target(100, 0, 0, True)
            probe.target(145, 10, 25, False)
            probe.target(340, 40, 66, False)
            self.assertEqual(
                probe.rows, [dict(limit=900, at=145, seconds=195, valid=30, errors=41)]
            )
            self.assertEqual(Probe(root).target(341, 0, 0, True), 1200)
            (root / "ALLOW_RATE_PROBE").unlink()
            self.assertEqual(Probe(root).target(342, 0, 0, True), 900)

    def test_generic_project_limits_cannot_override_route_specific_cap(self):
        ctrl = Controller()
        ctrl.ok = 299
        h = {}
        for k, v in (
            ("requests", 15000),
            ("tokens", 40000000),
            ("input-images", 250000),
        ):
            h["x-ratelimit-limit-" + k] = str(v)
            h["x-ratelimit-remaining-" + k] = str(v - 12)
        self.assertFalse(ctrl.headroom(1000))
        ctrl.observe(response("a"), h, 1, 1000)
        self.assertTrue(ctrl.headroom(1001))
        self.assertEqual(ctrl.verified_direct_ceiling, 880)
        self.assertFalse(ctrl.headroom(1060))
        low_images = {
            **h,
            "x-ratelimit-limit-input-images": "120000",
            "x-ratelimit-remaining-input-images": "115000",
        }
        ctrl.observe(response("b"), low_images, 1, 1002)
        self.assertEqual(ctrl.verified_direct_ceiling, 880)
        ctrl.observe(response("c"), {**h, "x-ratelimit-remaining-tokens": "0"}, 1, 1003)
        self.assertFalse(ctrl.headroom(1003))
        with tempfile.TemporaryDirectory() as d:
            led = Ledger(Path(d) / "db")
            for _ in range(3):
                self.assertTrue(led.admit("batch", 240, 100, batch_limit=840))
            self.assertTrue(led.admit("flex", 200, 100, direct_limit=50000))
            self.assertFalse(led.admit("flex", 1, 100))
            self.assertFalse(led.admit("flex", 1, 100, direct_limit=50000))
            self.assertFalse(led.admit("batch", 240, 100, batch_limit=50000))
            peer = Ledger(Path(d) / "db")
            led.cool(300)
            peer.cool(200)  # A later reply with a shorter reset must not undo it.
            self.assertFalse(peer.admit("batch", 1, 299))
            self.assertTrue(peer.admit("flex", 240, 301, direct_limit=50000))
            self.assertTrue(peer.admit("flex", 160, 301, direct_limit=50000))
            self.assertFalse(peer.admit("flex", 1, 301, direct_limit=50000))
            self.assertTrue(peer.admit("batch", 240, 301))
            self.assertFalse(peer.admit("batch", 1, 301))
            self.assertTrue(
                all(peer.admit("flex", 220, 1201, direct_limit=50000) for _ in range(4))
            )
            self.assertFalse(peer.admit("flex", 1, 1201, direct_limit=50000))

    def test_per_request_capacity_signal_does_not_suspend_unrelated_healthy_work(self):
        ctrl = Controller()
        for i in range(20):
            ctrl.observe(response(str(i)), {}, 0.2, 100 + i)
        w = ctrl.width
        ctrl.observe(
            failure("new", 1, "resource_unavailable", 429, "flex_unavailable"),
            {"retry-after": "120"},
            0.4,
            121,
        )
        self.assertEqual(ctrl.width, w)
        self.assertFalse(ctrl.stop)
        self.assertLessEqual(ctrl.blocked_until, 121)
        ctrl.observe(
            failure("busy", 1, "rejected", 429, "rate_limit_exceeded"),
            {"retry-after": "30"},
            0.3,
            122,
        )
        self.assertGreaterEqual(ctrl.blocked_until, 152)

    def test_atomic_shared_admission_and_transport(self):
        with tempfile.TemporaryDirectory() as d:
            a = Ledger(Path(d) / "budget.sqlite")
            b = Ledger(Path(d) / "budget.sqlite")
            for _ in range(3):
                self.assertTrue(a.admit("batch", 240, 100))
            for _ in range(200):
                self.assertTrue(b.admit("flex", 1, 100))
            self.assertFalse(a.admit("flex", 1, 159.9))
            self.assertTrue(a.admit("batch", 240, 160, batch_limit=240))
            self.assertFalse(a.admit("batch", 1, 160, batch_limit=240))
            a.reserve(5, "sha", 3, 10, "flex")
            with self.assertRaises(ValueError):
                b.reserve(5, "sha", 3, 10, "batch")
            with self.assertRaises(ValueError):
                batch.submit_one(None, None, {"transport": "flex"})

    def test_controller_tier_and_project_headroom(self):
        ctrl = Controller()
        ctrl.observe(
            response("q"),
            {
                "x-ratelimit-limit-tokens": "400000",
                "x-ratelimit-remaining-tokens": "1000",
                "x-ratelimit-reset-tokens": "2s",
            },
            0.5,
            100,
        )
        self.assertEqual(ctrl.rpm, 70)
        self.assertEqual(ctrl.blocked_until, 102)
        self.assertEqual(ctrl.width, 2)
        ctrl.observe(response("q", "default"), {}, 0.5, 105)
        self.assertTrue(ctrl.stop)
        self.assertAlmostEqual(reset_seconds("1m5.5s"), 65.5)

    def test_prepaid_pack_survives_crash_and_never_resubmits_ambiguous_row(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ledger = Ledger(root / "budget.sqlite")
            sp = root / "spool" / "000003"
            sp.mkdir(parents=True)
            (root / "packs").mkdir()
            data = []
            mapping = []
            requests = []
            for i in range(3):
                k = str(i)
                rid = "dt1-" + k
                data.append(
                    dict(id=k, seq=i, source="success", fold="train", provenance="{}")
                )
                mapping.append(dict(custom_id=rid, sample_id=k, input_bound=20))
                requests.append(
                    dict(
                        custom_id=rid,
                        method="POST",
                        url="/v1/responses",
                        body=dict(
                            service_tier="flex",
                            model=MODEL,
                            max_output_tokens=MAX_OUTPUT,
                            store=False,
                        ),
                    )
                )
            pq.write_table(pa.Table.from_pylist(data), packs_path(root / "packs", 3))
            f = sp / "requests.jsonl"
            m = sp / "requests.map"
            save_lines(f, requests)
            save_lines(m, mapping)
            c = dict(
                file=f.name,
                sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                map_sha256=hashlib.sha256(m.read_bytes()).hexdigest(),
                transport="flex",
                protocol="protocol",
                reservation=6 * upper(20),
                count=3,
            )
            save(sp / "manifest.json", c)
            ledger.reserve(3, c["sha256"], 3, c["reservation"], "flex")
            pack = Pack(root, 3, ledger)
            row = pack.next_ready(0)
            pack.claim(row)
            pack.done(row[0], response(row[0]))
            pack.claim(pack.next_ready(0))
            pack.file.close()
            pack.db.close()
            restored = Pack(root, 3, ledger)
            self.assertEqual(restored.next_ready(0)[0], "dt1-2")
            restored.retire_unsent()
            restored.finish(ledger)
            labels = list(lines(root / "labels" / "000003" / "labels.jsonl"))
            self.assertEqual(
                [
                    (x["id"], x["transport"], x["batch_id"], x["response_id"])
                    for x in labels
                ],
                [("0", "flex", None, "resp_dt1-0")],
            )
            actual = charge(response("q")["response"]["body"]["usage"], 20)
            self.assertEqual(ledger.committed(), actual + 2 * upper(20))


if __name__ == "__main__":
    unittest.main()

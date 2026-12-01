import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pipeline.transition_labels import funding
from pipeline.transition_labels.budget import CAP, MARGIN, Ledger, upper
from pipeline.transition_labels.common import lines, save


class FinalFlexTest(unittest.TestCase):
    def test_only_an_explicit_healthy_direct_route_takes_the_last_pack(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "flex").mkdir()
            active = dict(stop=None, accepted=10, target_packs=6)
            self.assertFalse(funding.tail_enabled(root, active, 100))
            (root / "flex/ALLOW_PARTIAL_FINAL_V1").touch()
            self.assertTrue(funding.tail_enabled(root, active, 0))
            self.assertFalse(funding.tail_enabled(root, active, 2 * 240 * upper(5000)))
            for k, v in (("target_packs", 0), ("stop", "accounting"), ("accepted", 0)):
                self.assertFalse(funding.tail_enabled(root, {**active, k: v}, 100))
            (root / "flex/DRAIN").touch()
            self.assertFalse(funding.tail_enabled(root, active, 100))
        for room in (0, upper(3000), 479 * upper(5000)):
            for batch in (0, 1, 50):
                self.assertEqual(
                    funding.routes(batch, 6, 0, room, False, partial_final=True),
                    ["flex"],
                )
                self.assertEqual(
                    funding.routes(batch, 6, 1, room, True, partial_final=True), []
                )

    def test_partial_real_parquet_uses_per_row_double_reservation(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from pipeline.transition_labels import campaign

        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "packs").mkdir()
            for n in (1, 2):
                pq.write_table(
                    pa.table({"id": [f"s{n}-{i}" for i in range(6)]}),
                    campaign.packs_path(root / "packs", n),
                )

            def fake_encode(r):
                return {"identity": r["id"]}, [], []

            prompt = SimpleNamespace(body_with_turn=lambda *a: {"input": []})
            with (
                patch.object(campaign, "encode", fake_encode),
                patch.object(campaign, "ceiling", return_value=3074),
            ):
                cost = 2 * upper(3074)
                sp, m = campaign.prepare(
                    root, 1, None, None, prompt, "original", 2 * cost + 5, "flex"
                )
                self.assertEqual(
                    (m["count"], m["reservation"], m["transport"]),
                    (2, 2 * cost, "flex"),
                )
                self.assertEqual(
                    [r["sample_id"] for r in lines(sp / "requests.map")],
                    ["s1-0", "s1-1"],
                )
                self.assertTrue(
                    all(
                        r["body"]["service_tier"] == "flex"
                        for r in lines(sp / m["file"])
                    )
                )
                with self.assertRaises(funding.UnfundableDirectRow) as exc:
                    campaign.prepare(
                        root, 2, None, None, prompt, "original", cost - 1, "flex"
                    )
                self.assertEqual(
                    (exc.exception.sample_id, exc.exception.bound), ("s2-0", 3074)
                )
                self.assertFalse((root / "spool/000002/manifest.json").exists())

    def test_exhaustion_requires_the_exact_closed_ledger_and_known_next_row(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            ledger = Ledger(root / "budget.sqlite")
            room = 2 * upper(3074) - 1
            total = CAP - MARGIN - room
            row = funding.UnfundableDirectRow("s2-0", 3074)
            self.assertGreater(room, upper(4000))
            self.assertFalse(funding.budget_exhausted(root, ledger))
            ledger.reserve(0, "0" * 64, 1, total)
            with self.assertRaises(ValueError):
                funding.record_tail(root, ledger, 1, row)
            ledger.settle(0, "0" * 64, total, 1)
            with self.assertRaises(ValueError):
                funding.record_tail(root, ledger, 4, row)
            with self.assertRaises(ValueError):
                funding.record_tail(
                    root, ledger, 1, funding.UnfundableDirectRow("s1", 6000)
                )
            funding.record_tail(root, ledger, 1, row)
            self.assertTrue(funding.budget_exhausted(root, ledger))
            proof = root / "unfundable-flex-row-v1.json"
            v = json.loads(proof.read_text())
            save(proof, {**v, "remaining_nano": 0})
            self.assertFalse(funding.budget_exhausted(root, ledger))
            save(proof, v)
            ledger.reserve(1, "1" * 64, 1, 1)
            with self.assertRaises(ValueError):
                funding.budget_exhausted(root, ledger)
            ledger.db.close()


if __name__ == "__main__":
    unittest.main()

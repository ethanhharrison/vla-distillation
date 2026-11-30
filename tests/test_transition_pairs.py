import json
import tempfile
import unittest
from pathlib import Path

from pipeline.transition_labels.budget import (
    CAP,
    MARGIN,
    MAX_OUTPUT,
    MODEL,
    Ledger,
    NoRoom,
    upper,
)
from pipeline.transition_labels.data import SOURCES
from pipeline.transition_labels.common import digest, save
from pipeline.transition_labels.flex import failure
from pipeline.transition_labels.pair_review import (
    CRITERIA,
    PROTOCOL,
    casebook,
    judgments,
    label_html,
)
from pipeline.transition_labels.pair_study import NAME, decode, select
from pipeline.transition_labels.pair_wire import assess
from pipeline.transition_labels.request import FIELDS


def label(text):
    return {s: {k: text for k in fields} for s, fields in FIELDS.items()}


class PairedTest(unittest.TestCase):
    def test_study_and_main_jobs_share_one_hard_cap(self):
        with tempfile.TemporaryDirectory() as t:
            a = Ledger(Path(t) / "db")
            b = Ledger(Path(t) / "db")
            sha = "a" * 64
            a.study(NAME, sha, 120)
            with self.assertRaises(NoRoom):
                b.reserve(0, "z", 1, CAP - MARGIN - 119)
            a.study(NAME, sha, 120)
            self.assertEqual(b.committed(), 120)
            a.study(NAME, sha, 120, 19)
            b.reserve(0, "z", 1, CAP - MARGIN - 19)
            self.assertEqual(a.committed(), CAP - MARGIN)
            with self.assertRaises(ValueError):
                a.study(NAME, sha, 120, 18)
            with self.assertRaises(ValueError):
                a.study(NAME, "b" * 64, 120)

    def test_pair_name_mapping_and_uncertain_cost(self):
        ids = ["red", "blue"]
        a, b = label("red"), label("blue")
        row = dict(ids=ids, input_bound=3100, output_cap=2048)
        body = {
            "model": MODEL,
            "service_tier": "flex",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": json.dumps({"B": b, "A": a})}
                    ],
                }
            ],
        }
        self.assertEqual(decode(body, ids), dict(red=a, blue=b))
        raw = {
            "response": {"status_code": 200, "body": body},
            "disposition": "response",
        }
        self.assertEqual(assess(row, raw, 2)["nano"], 2 * upper(3100, 2048))
        self.assertEqual(
            assess(
                row, failure("q", 1, "resource_unavailable", 429, "flex_unavailable"), 1
            )["nano"],
            0,
        )
        self.assertEqual(
            assess(row, failure("q", 1, "rejected", 500, "bad"), 1)["nano"],
            2 * upper(3100, 2048),
        )
        body["output"][0]["content"][0]["text"] = json.dumps({"A": a, "OTHER": b})
        with self.assertRaises(ValueError):
            decode(body, ids)
        self.assertGreater(upper(3100, 2048), upper(3100, MAX_OUTPUT))

    def test_stratification_unique_trajectories_and_position_balance(self):
        cases = []
        for s in SOURCES:
            for q in range(4):
                for i in range(6):
                    k = f"{s}-{q}-{i}"
                    cases.append(
                        dict(
                            source=s,
                            id=k,
                            provenance=dict(
                                identity=k, org=f"{s}-{i}", retained_start=q, eligible=4
                            ),
                        )
                    )
        pairs = select(cases)
        self.assertEqual(pairs, select(list(reversed(cases))))
        self.assertEqual(len({r["id"] for a in pairs for r in a}), 48)
        for pair in pairs:
            for r in pair:
                r["identity"] = r["provenance"]["identity"]
        book = casebook(pairs)
        self.assertEqual(len(set(i["code"] for i in book)), 48)
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            save(root / "cases.json", pairs)
            save(
                root / "review/protocol.json",
                dict(
                    protocol=PROTOCOL,
                    criteria=CRITERIA,
                    panel=[c["code"] for c in book[:24]],
                    case_sha=digest(pairs),
                ),
            )
            c = book[0]
            sid = c["member"]["id"]
            scores = [
                dict(code=c["code"], X=[1, 2, False], Y=[2, 0, True], note="check")
            ]
            save(root / "review/judgments.json", scores)
            labels = {arm: {sid: label("<script>")} for arm in c["xy"]}
            self.assertEqual(
                judgments(root, book, labels)[c["code"]][c["xy"][1]], [2, 0, True]
            )
            del labels["pair"][sid]
            with self.assertRaises(ValueError):
                judgments(root, book, labels)
            self.assertNotIn("<script>", label_html(label("<script>")))
        for s in SOURCES:
            for pos in (0, 1):
                self.assertEqual(sum(p[pos]["source"] == s for p in pairs), 8)
            for q in range(4):
                self.assertEqual(
                    sum(
                        c["member"]["source"] == s and c["quartile"] == q
                        for c in book[:24]
                    ),
                    2,
                )
                self.assertEqual(
                    sum(
                        r["source"] == s and r["provenance"]["retained_start"] == q
                        for p in pairs
                        for r in p
                    ),
                    4,
                )


if __name__ == "__main__":
    unittest.main()

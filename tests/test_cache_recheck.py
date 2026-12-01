import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from pipeline.transition_labels.common import save, save_lines
from pipeline.transition_labels.prefix_cache import RECHECK, mode, use_static


class RecheckTests(unittest.TestCase):
    def pack(self, root, n, savings=True, omit=False):
        sp, lab = (root / d / f"{n:06d}" for d in ("spool", "labels"))
        sp.mkdir(parents=True)
        lab.mkdir(parents=True)
        rows, labels = [], []
        for i in range(240):
            sid = f"{n}-{i}"
            static = use_static("recheck", n, i)
            rows.append(
                dict(
                    sample_id=sid,
                    cache_group="static" if static else "control",
                    input_bound=3080,
                )
            )
            u = dict(
                input_tokens=2946,
                output_tokens=240,
                input_tokens_details=dict(
                    cached_tokens=1900 if static and savings else 0,
                    cache_write_tokens=0,
                ),
            )
            if not (omit and i == 1):
                labels.append(dict(id=sid, usage=u))
        save_lines(sp / "requests.map", rows)
        sha = hashlib.sha256((sp / "requests.map").read_bytes()).hexdigest()
        save(
            sp / "manifest.json",
            dict(sha256="a" * 64, map_sha256=sha, transport="flex"),
        )
        save(lab / "receipt.json", dict(input_sha="a" * 64))
        save_lines(lab / "labels.jsonl", labels)
        save(lab / "archive.json", dict(valid=len(labels)))

    def test_only_promote_verified_inputs_and_keep_ongoing_controls(self):
        for savings, omit in ((True, False), (False, False), (True, True)):
            with (
                self.subTest(savings=savings, omit=omit),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = Path(tmp)
                self.assertEqual(mode(root, 30, "flex"), "control")
                (root / "flex").mkdir()
                (root / "flex" / "ENABLE_STATIC_RECHECK_V2").touch()
                self.assertEqual(mode(root, 29, "batch"), "control")
                self.assertFalse((root / (RECHECK + "-trial.json")).exists())
                for n in range(30, 34):
                    self.assertEqual(mode(root, n, "flex"), "recheck")
                    self.assertEqual(
                        sum(use_static("recheck", n, i) for i in range(240)), 120
                    )
                    self.assertEqual(mode(root, 34, "flex"), "control")
                    self.pack(root, n, savings, omit and n == 32)
                after = mode(root, 34, "flex")
                self.assertEqual(
                    after, "static-audited" if savings and not omit else "control"
                )
                self.assertEqual(mode(root, 35, "batch"), "control")
                self.assertEqual(mode(root, 29, "flex"), "control")
                self.assertEqual(
                    sum(use_static(after, 34, i) for i in range(240)),
                    228 if after == "static-audited" else 0,
                )
                verdict = json.loads((root / (RECHECK + "-decision.json")).read_text())
                self.assertEqual([p["num"] for p in verdict["packs"]], [30, 31, 32, 33])

    def test_mismatched_request_maps_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / (RECHECK + "-trial.json"), dict(first=30, packs=4, size=240))
            self.pack(root, 30)
            (root / "spool" / "000030" / "requests.map").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "map mismatch"):
                mode(root, 34, "flex")


if __name__ == "__main__":
    unittest.main()

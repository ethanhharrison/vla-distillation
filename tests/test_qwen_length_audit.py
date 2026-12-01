import unittest
from pipeline.qwen_transition.length_audit import from_histogram


class LengthAuditTests(unittest.TestCase):
    def test_counts_real_inputs_without_eos_and_scored_targets_with_eos(self):
        got = from_histogram({700: 2, 1025: 1}, prefix=679)
        self.assertEqual(got["rows"], 3)
        self.assertEqual(got["input_tokens"], 2 * 700 + 1025)
        self.assertEqual(got["supervised_tokens"], 2 * (21 + 1) + 346 + 1)
        self.assertEqual(got["beyond_1024"], 1)
        self.assertEqual(got["lengths"], dict(p50=700, p95=1025, p99=1025, max=1025))

    def test_empty_fold_is_not_a_complete_length_audit(self):
        with self.assertRaises(ValueError):
            from_histogram({}, prefix=679)

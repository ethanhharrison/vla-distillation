import unittest

import numpy as np

from pipeline.qwen_transition.dataset import Order
from pipeline.qwen_transition.example import (
    HEIGHT,
    WIDTH,
    TOKENS_PER_IMAGE,
    image_positions,
    patch_layout,
)


class InputTests(unittest.TestCase):
    def test_layer_trace_positions_and_in_order_residuals(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from pipeline.qwen_transition.layer_probe import Trace, positions

        ids = np.tile(np.r_[np.zeros(3, int), np.full(TOKENS_PER_IMAGE, 7)], 4)
        chosen = positions(ids, [5, 500])
        self.assertIn(3, chosen)
        self.assertIn(len(ids) - 1, chosen)
        with self.assertRaises(ValueError):
            positions(ids[:-1], [5])
        with TemporaryDirectory() as tmp:
            t = Trace(Path(tmp) / "trace.npz", [3, 5])
            for i in range(40):
                t.capture(np.full((2, 2048), i), np.full((2, 2048), i + 1))
            t.save()
            with np.load(t.path) as z:
                np.testing.assert_array_equal(z["positions"], [3, 5])
                self.assertEqual(z["after"][-1, 0, 0], 40)
            t.rows[0], t.rows[1] = t.rows[1], t.rows[0]
            with self.assertRaises(AssertionError):
                t.save()

    def test_hf_padding_control_excludes_eos_and_preserves_views(self):
        try:
            import torch
        except ImportError:
            self.skipTest("HF reference runtime requires torch")
        from pipeline.qwen_transition.reference import padded_student_inputs

        tokens = torch.arange(6)[None, :]
        args = dict(
            input_ids=tokens,
            attention_mask=torch.ones_like(tokens),
            mm_token_type_ids=tokens % 2,
            pixel_values=torch.zeros(1),
        )
        out = padded_student_inputs(args, 5, 128, 42)
        for key, fill in (
            ("input_ids", 42),
            ("attention_mask", 0),
            ("mm_token_type_ids", 0),
        ):
            self.assertTrue(torch.equal(out[key][:, :5], args[key][:, :5]))
            self.assertTrue(torch.all(out[key][:, 5:] == fill))
            self.assertEqual(tuple(out[key].shape), (1, 128))
        self.assertIs(out["pixel_values"], args["pixel_values"])
        self.assertEqual(tuple(args["input_ids"].shape), (1, 6))
        with self.assertRaises(ValueError):
            padded_student_inputs(args, 5, 4, 42)

    def test_reference_probes_include_real_tokens_on_both_sides_of_boundary(self):
        from pipeline.qwen_transition.reference import score_positions

        self.assertEqual(
            score_positions(679, 1033, [1024, 1023, 1024]), [678, 684, 1023, 1024, 1032]
        )
        for pos in (677, 1033):
            with self.subTest(pos=pos), self.assertRaises(ValueError):
                score_positions(679, 1033, [pos])

    def test_reference_shard_requires_exact_bytes_and_unique_row(self):
        import hashlib
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import pyarrow as pa
        import pyarrow.parquet as pq
        from pipeline.qwen_transition.reference import archive_example
        from pipeline.transition_labels.data import SLOTS
        from pipeline.transition_labels.request import FIELDS

        label = {s: {k: k for k in keys} for s, keys in FIELDS.items()}
        views = {s: s.encode() for s in SLOTS}
        row = {"id": "wanted", "answer": json.dumps(label), **views}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.parquet"
            pq.write_table(pa.Table.from_pylist([{**row, "id": "other"}, row]), path)
            h = hashlib.sha256(path.read_bytes()).hexdigest()
            sid, answer, images = archive_example(path, h, "wanted")
            self.assertEqual(
                (sid, json.loads(answer), images), ("wanted", label, views)
            )
            for sha, sid in ((h, "unknown"), ("0" * 64, "wanted")):
                with self.subTest(sha=sha, sid=sid), self.assertRaises(ValueError):
                    archive_example(path, sha, sid)
            pq.write_table(pa.Table.from_pylist([row, row]), path)
            with self.assertRaises(ValueError):
                archive_example(
                    path, hashlib.sha256(path.read_bytes()).hexdigest(), "wanted"
                )

    def test_forward_gate_cannot_cross_layout_or_golden_inputs(self):
        from pipeline.qwen_transition.example import REVISION
        from pipeline.qwen_transition.train import (
            forward_placement,
            verify_forward_gate,
        )

        layout = forward_placement(128, 1, 4, 1024, 256, "minimal")
        math = dict(attention="flash", float32_router=True, gdn="jax")
        g = dict(
            passed=True,
            platform="tpu",
            hf_revision=REVISION,
            math=math,
            placement=layout,
            reference_sha256="a" * 64,
            batch_protocol="real-minibatch-causal-v2",
        )
        verify_forward_gate(g, math, layout, "a" * 64)
        for k, v in (
            ("devices", 32),
            ("expert", 8),
            ("slices", 2),
            ("seq_len", 1408),
            ("batch", 128),
            ("remat", "full"),
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                verify_forward_gate(g, math, {**layout, k: v}, "a" * 64)
        for change in (
            dict(passed=False),
            dict(batch_protocol="broadcast"),
            dict(placement=None),
            dict(reference_sha256="b" * 64),
            dict(math={**math, "float32_router": False}),
        ):
            with self.assertRaises(ValueError):
                verify_forward_gate({**g, **change}, math, layout, "a" * 64)

    def test_math_signature_uses_maxtext_enum_values(self):
        from enum import Enum
        from types import SimpleNamespace
        from pipeline.qwen_transition.train import math_signature

        class MatmulPrecision(str, Enum):
            HIGHEST = "highest"

        sig = math_signature(
            SimpleNamespace(
                attention="flash",
                float32_gate_logits=True,
                use_tokamax_gdn=False,
                matmul_precision=MatmulPrecision.HIGHEST,
            )
        )
        self.assertEqual(sig["matmul_precision"], "highest")
        self.assertEqual(sig["vision"], "q36-merger-position-v1")

    def test_missing_vision_signature_never_qualifies_an_old_gate(self):
        from pipeline.qwen_transition.example import REVISION
        from pipeline.qwen_transition.train import verify_forward_gate
        from pipeline.qwen_transition.vision_parity import RELEASED_PROFILE, profile_id

        sig = {"vision": profile_id(RELEASED_PROFILE), "gdn": "jax"}
        place = {"batch": 256, "seq_len": 1152}
        gate = dict(
            passed=True,
            hf_revision=REVISION,
            platform="tpu",
            batch_protocol="real-minibatch-causal-v2",
            math=sig,
            placement=place,
            reference_sha256="a" * 64,
        )
        verify_forward_gate(gate, sig, place, "a" * 64)
        for old in ({"gdn": "jax"}, {**sig, "vision": profile_id("native")}):
            with self.assertRaises(ValueError):
                verify_forward_gate({**gate, "math": old}, sig, place, "a" * 64)

    def test_final_training_cannot_reuse_same_shape_different_data_or_smoke(self):
        from pipeline.qwen_transition.example import REVISION
        from pipeline.qwen_transition.train import (
            forward_placement,
            verify_final_training_check,
        )

        shape = forward_placement(128, 1, 8, 1024, 256, "minimal")
        sig = dict(gdn="jax", float32_router=True)
        sha = "d" * 64
        gate = dict(
            **shape,
            passed=True,
            hf_revision=REVISION,
            math=sig,
            gdn_kernel="jax",
            tiles=2,
            step=10,
            manifest_sha256=sha,
            qualification_only=False,
        )
        verify_final_training_check(gate, sig, shape, 2, sha)
        for change in (
            {"manifest_sha256": "c" * 64},
            {"qualification_only": True},
            {"batch": 128},
            {"step": 9},
            {"tiles": 1},
            {"math": {}},
            {"passed": False},
            {"devices": 32},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_final_training_check({**gate, **change}, sig, shape, 2, sha)
        old = {
            k: v
            for k, v in gate.items()
            if k not in ("manifest_sha256", "qualification_only", "batch")
        }
        with self.assertRaises(ValueError):
            verify_final_training_check(old, sig, shape, 2, sha)

    def test_reference_replaces_only_its_two_global_lanes(self):
        from types import SimpleNamespace
        from pipeline.qwen_transition.train import mix_reference

        keys = ("inputs", "inputs_position", "inputs_segmentation", "images")
        ref = {k: np.arange(3) + 1000 + i for i, k in enumerate(keys)}
        for local in ([0, 1], [127, 128], [254, 255]):
            rows = {k: np.tile(np.asarray(local)[:, None], (1, 3)) for k in keys}
            loader = SimpleNamespace(
                lanes=local, host_batch=lambda _: rows, distribute=lambda x: x
            )
            result = mix_reference(loader, {0: ref, 255: ref})
            for n, lane in enumerate(local):
                for k in keys:
                    np.testing.assert_array_equal(
                        result[k][n], ref[k] if lane in (0, 255) else np.full(3, lane)
                    )

    def test_causality_controls_only_change_the_intended_tokens(self):
        from pipeline.qwen_transition.train import reference_controls

        ref = {
            "inputs": np.array([4, 5, 6, 7, 8, 9, 0, 0]),
            "inputs_segmentation": np.array([1, 1, 1, 1, 1, 1, 0, 0]),
        }
        a = reference_controls(ref, 2)
        np.testing.assert_array_equal(a[0]["inputs"], [4, 5, 6, 7, 8, 9, 0, 0])
        np.testing.assert_array_equal(a[1]["inputs"], [4, 5, 6, 9, 7, 8, 0, 0])
        np.testing.assert_array_equal(a[254]["inputs"], [4, 5, 6, 7, 8, 9, 7, 7])
        self.assertIs(a[0], a[255])

    def test_final_eval_cannot_replace_train_metrics(self):
        import json
        from pathlib import Path
        from types import SimpleNamespace
        from pipeline.qwen_transition.metrics_io import extract, split_eval_upload

        data = {}

        def put(uri, filename):
            data[uri] = json.loads(Path(filename).read_text())

        def prepare(metrics, step, name):
            return {"step": step, "run_name": name, **metrics["scalar"]}

        def native(logger, metrics, step, kind):
            data["train"] = prepare(metrics, step, logger.config.run_name)

        logger = SimpleNamespace(
            config=SimpleNamespace(run_name="unit", metrics_dir="gs://same/")
        )
        write = split_eval_upload(native, prepare, put)
        write(logger, {"scalar": {"learning/loss": 1.1}}, 9, "train")
        write(logger, {"scalar": {"eval/avg_loss": 9.0}}, 9, "running_eval")
        write(logger, {"scalar": {"eval/avg_loss": 1.2}}, 9, "eval")
        self.assertEqual(set(data), {"train", "gs://same/eval_step_000009.txt"})
        rows = {}
        for values in data.values():
            extract(rows, values, "unit")
        self.assertEqual(
            rows, {(9, 0): {"learning/loss": 1.1}, (9, 1): {"eval/avg_loss": 1.2}}
        )

    def test_forward_and_backward_attention_tiles_divide_actual_context(self):
        from pipeline.qwen_transition.train import splash_tiles

        for length, block in (
            (1024, 512),
            (1152, 128),
            (1280, 256),
            (1408, 128),
            (1536, 512),
        ):
            tiles = splash_tiles(length)
            self.assertEqual(len(tiles), 8)
            self.assertEqual(set(tiles.values()), {block})
            self.assertEqual(length % block, 0)
        with self.assertRaises(ValueError):
            splash_tiles(1001)

    def test_epoch_and_half_coverage(self):
        for n in (1, 239, 256, 511, 512, 513, 19_721, 137_397):
            order = Order(n)
            expected = [(n + 1) // 2, n // 2] * 2
            totals = [0] * 4
            for lane in range(order.batch):
                count = order.offsets[lane + 1] - order.offsets[lane]
                for epoch in (0, 1):
                    actual = []
                    p = order.epoch(lane, epoch)
                    for j in range(
                        epoch * 2 * order.half_steps, (epoch + 1) * 2 * order.half_steps
                    ):
                        x = order.entry(lane, j, p)
                        if x is not None:
                            actual.append(x)
                            totals[j // order.half_steps] += 1
                    self.assertEqual(sorted(actual), list(range(count)))
            self.assertEqual(totals, expected)

    def test_patch_order_matches_physical_pixels(self):
        rng = np.random.default_rng(7)
        raw = rng.integers(0, 256, (2, 4, HEIGHT, WIDTH, 3), dtype=np.uint8)
        result = patch_layout(raw, np).reshape(
            2, 4, HEIGHT // 32, WIDTH // 32, 2, 2, 3, 2, 16, 16
        )
        np.testing.assert_array_equal(
            result[:, :, :, :, :, :, :, 0], result[:, :, :, :, :, :, :, 1]
        )
        for b, i, y, x, c in [
            (0, 2, 0, 0, 1),
            (1, 3, 175, 255, 2),
            (1, 0, 287, 511, 0),
        ]:
            self.assertAlmostEqual(
                result[
                    b,
                    i,
                    y // 32,
                    x // 32,
                    y % 32 // 16,
                    x % 32 // 16,
                    c,
                    0,
                    y % 16,
                    x % 16,
                ],
                float(raw[b, i, y, x, c]) / 127.5 - 1,
                places=6,
            )

    def test_image_positions(self):
        ids = [1, 2] + [17] * TOKENS_PER_IMAGE + [3, 4] + [17] * TOKENS_PER_IMAGE + [5]
        p = image_positions(ids, 17)
        np.testing.assert_array_equal(p[2], [2, 2, 2])
        np.testing.assert_array_equal(p[2 + TOKENS_PER_IMAGE - 1], [2, 10, 17])
        np.testing.assert_array_equal(p[-1], [36, 36, 36])
        with self.assertRaises(ValueError):
            image_positions([17, 17], 17)

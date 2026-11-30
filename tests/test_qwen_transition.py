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

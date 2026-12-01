import unittest
from types import SimpleNamespace

import numpy as np


class VisionParity(unittest.TestCase):
    def test_patch_merger_values_and_gradients_match_released_activation(self):
        try:
            import jax
            import jax.numpy as jnp
            import torch
            import torch.nn.functional as F
        except ImportError as exc:
            self.skipTest(str(exc))
        from pipeline.qwen_transition.vision_parity import merged_patches

        # Use independent framework operations and non-commuting layers so that
        # a wrong activation, shuffle, or normalization order changes the result.
        rng = np.random.default_rng(4)
        x, a, b = (
            rng.normal(size=s).astype("float32") for s in ((2, 8, 3), (12, 13), (13, 7))
        )
        for post in (False, True):
            with self.subTest(post=post):
                m = SimpleNamespace(
                    config=SimpleNamespace(
                        spatial_merge_size_for_vit=2, hidden_size_for_vit=3
                    ),
                    use_postshuffle_norm=post,
                    ln_q=lambda u: (u - u.mean(-1, keepdims=True))
                    * jax.lax.rsqrt(u.var(-1, keepdims=True) + 1e-6),
                    mlp_0=lambda u: u @ jnp.asarray(a),
                    mlp_2=lambda u: u @ jnp.asarray(b),
                )
                xt = torch.tensor(x, requires_grad=True)
                v = xt.reshape(2, 2, 12) if post else xt
                h = F.layer_norm(v, (v.shape[-1],), eps=1e-6).reshape(2, 2, 12)
                y = F.gelu(
                    h @ torch.from_numpy(a), approximate="none"
                ) @ torch.from_numpy(b)
                y.sum().backward()
                jx = jnp.asarray(x)
                np.testing.assert_allclose(
                    merged_patches(m, jx), y.detach(), atol=6e-6, rtol=2e-5
                )
                dx = jax.grad(lambda z: merged_patches(m, z).sum())(jx)
                np.testing.assert_allclose(dx, xt.grad, atol=3e-5, rtol=5e-5)

    def test_switch_is_local_to_target_subclasses_and_restored(self):
        try:
            from maxtext.models import qwen3, qwen3_5_vision as v
        except ImportError as exc:
            self.skipTest(str(exc))
        from pipeline.qwen_transition.vision_parity import (
            PROFILES,
            COMPUTE_PROBE,
            vision_profile,
        )

        projector = v.Qwen3_5MoeVisionProjector
        encoder = v.Qwen3_5MoeVisionEncoder
        native = (encoder.__init__, projector.__call__)
        block = qwen3.Qwen3OmniMoeVisionBlock.__call__
        projector_init = projector.__init__
        for mode in PROFILES:
            with self.subTest(mode=mode), vision_profile(mode):
                self.assertEqual(encoder.__init__ is not native[0], "position" in mode)
                self.assertEqual(projector.__call__ is not native[1], "merger" in mode)
                self.assertEqual(
                    projector.__init__ is not projector_init, mode == COMPUTE_PROBE
                )
                self.assertIs(qwen3.Qwen3OmniMoeVisionBlock.__call__, block)
                self.assertIs(qwen3.Qwen3OmniMoeVisionProjector.__call__, native[1])
            self.assertEqual((encoder.__init__, projector.__call__), native)

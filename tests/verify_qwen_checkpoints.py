"""Real local Orbax round trip of the SFT milestones; use the pinned MaxText env."""

import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from maxtext.common import checkpointing as ckpt
from maxtext.common.train_state_nnx import TrainStateNNX
from maxtext.configs import pyconfig

from pipeline.qwen_transition.train import integrate, pin_root


def state(seed):
    model = nnx.Linear(12, 7, rngs=nnx.Rngs(seed))
    return TrainStateNNX(model, nnx.Optimizer(model, optax.adamw(1e-3), wrt=nnx.Param))


def update(s, step):
    x = jnp.sin(jnp.arange(48, dtype=jnp.float32).reshape(4, 12) + step)
    grad = nnx.grad(lambda m: jnp.mean((m(x) - step / 17.0) ** 2))(s.model)
    s.apply_gradients(grad)


def same(a, b):
    def pure(s):
        return nnx.state(s).to_pure_dict()

    assert jax.tree.structure(pure(a)) == jax.tree.structure(pure(b))
    for x, y in zip(jax.tree.leaves(pure(a)), jax.tree.leaves(pure(b)), strict=True):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def main():
    assert jax.devices()[0].platform == "cpu"
    root = pin_root()
    integrate(dict(half_steps=3, prefix_tokens=679), None, None)
    with tempfile.TemporaryDirectory() as tmp:
        settings = dict(
            base_output_directory=tmp,
            run_name="tiny-restore",
            hardware="cpu",
            skip_jax_distributed_system=True,
            steps=12,
            per_device_batch_size=1,
            checkpoint_period=100000000,
            enable_checkpointing=True,
            save_checkpoint_on_start=False,
            enable_autocheckpoint=True,
            async_checkpointing=True,
            enable_tensorboard=False,
        )
        cfg = pyconfig.initialize(
            [
                "ckpt-test",
                str(root / "configs/base.yml"),
                *[f"{k}={v}" for k, v in settings.items()],
            ]
        )

        def manager():
            return ckpt.create_orbax_checkpoint_manager(
                str(Path(tmp) / "weights"),
                True,
                True,
                cfg.checkpoint_period,
                enable_autocheckpoint=True,
            )

        reference, interrupted = state(251), state(251)
        m = manager()
        for step in range(6):
            update(interrupted, step)
            update(reference, step)
            ckpt.maybe_save_checkpoint(m, interrupted, cfg, None, step)
        ckpt.wait_until_finished(m)
        assert list(ckpt.all_steps(m)) == [2, 5]
        m.close()
        m = manager()
        resumed = state(999)
        full, partial = ckpt.load_state_if_possible(
            m,
            None,
            "",
            "",
            1,
            nnx.state(resumed),
            dataset_type="synthetic",
            maxtext_config=cfg,
        )
        assert partial is None
        nnx.update(resumed, full["items"])
        same(resumed, reference)
        for step in range(int(resumed.optimizer.step), 12):
            update(resumed, step)
            update(reference, step)
            ckpt.maybe_save_checkpoint(m, resumed, cfg, None, step)
        ckpt.maybe_save_checkpoint(m, resumed, cfg, None)
        ckpt.wait_until_finished(m)
        assert list(ckpt.all_steps(m)) == [2, 5, 8, 11]
        same(resumed, reference)
        m.close()
    print(
        "PASS: exactly 4 full-state milestones; restored at update 6; all final leaves bit-identical."
    )


if __name__ == "__main__":
    main()

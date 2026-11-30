"""Finite native128 checkpoint drill, not production Qwen training or a checkpoint parent."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from jax.experimental import multihost_utils as mh
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from maxtext.common import checkpointing as ckpt
from maxtext.common.train_state_nnx import TrainStateNNX
from maxtext.configs import pyconfig

from pipeline.qwen_transition.train import integrate, pin_root
from pipeline.transition_labels.records import checked_bucket


class Small(nnx.Module):
    def __init__(self, seed, matrix):
        x = np.random.default_rng(seed).normal(size=(128, 256)).astype("float32")
        self.kernel = nnx.Param(
            jax.make_array_from_callback(x.shape, matrix, lambda i: x[i])
        )


def state(seed, mesh):
    matrix = NamedSharding(mesh, P("fsdp", "expert"))
    scalar = NamedSharding(mesh, P())
    m = Small(seed, matrix)
    s = TrainStateNNX(m, nnx.Optimizer(m, optax.adamw(1e-3), wrt=nnx.Param))

    def place(x):
        target = scalar if x.ndim == 0 else matrix
        if x.sharding == target:
            return x
        if x.is_fully_addressable:
            a = np.asarray(x)
            return jax.make_array_from_callback(a.shape, target, lambda i: a[i])
        return jax.jit(lambda v: v, out_shardings=target)(x)

    nnx.update(s, jax.tree.map(place, nnx.state(s)))
    return s


@nnx.jit
def update(s, target):
    grad = nnx.grad(lambda model: jnp.mean(jnp.square(model.kernel[...] - target)))(
        s.model
    )
    s.apply_gradients(grad)


def fingerprints(s):
    leaves = jax.tree_util.tree_flatten_with_path(nnx.state(s).to_pure_dict())[0]
    local = {}
    for path, leaf in leaves:
        name = jax.tree_util.keystr(path)
        assert leaf.ndim == 0 or len(leaf.global_shards) == 128
        for shard in leaf.addressable_shards:
            value = np.asarray(shard.data)
            k = (name, repr(shard.index), shard.device.id)
            local[k] = hashlib.sha256(value.tobytes()).hexdigest()
    return local


def equal(actual, reference, step):
    ok = fingerprints(actual) == fingerprints(reference)
    passed = np.asarray(mh.process_allgather(np.int32(ok))).reshape(-1)
    if len(passed) != 32 or not passed.all():
        raise ValueError(
            f"Per-worker parameters or optimizer state differ at update {step}"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--proof", type=Path, required=True)
    a = p.parse_args()
    if not re.fullmatch(r"native128-resume-[0-9]+-v[0-9]+", a.name):
        raise ValueError("This test only writes under a dedicated qualification prefix")
    bucket = checked_bucket("pranav-us-east5")
    jax.distributed.initialize()
    if (
        jax.device_count() != 128
        or jax.process_count() != 32
        or jax.devices()[0].platform != "tpu"
    ):
        raise ValueError(
            "Expected exactly one authorized native 128-chip v5p and all 32 processes"
        )
    prefix = "droid_transition_terra_v1/qualification/" + a.name
    if jax.process_index() == 0:
        bucket.blob(prefix + "/started.json").upload_from_string(
            json.dumps(dict(devices=128, workers=32)),
            if_generation_match=0,
            content_type="application/json",
        )
    mh.sync_global_devices("q36-qualified-empty-prefix")
    uri = f"gs://{bucket.name}/{prefix}"
    mesh = Mesh(np.asarray(jax.devices()).reshape(16, 8), ("fsdp", "expert"))
    pinned = pin_root()
    integrate(dict(half_steps=3, prefix_tokens=679), None, None)
    options = dict(
        base_output_directory=uri,
        run_name="fixture",
        hardware="tpu",
        skip_jax_distributed_system=True,
        steps=12,
        per_device_batch_size=2,
        checkpoint_period=100000000,
        enable_checkpointing=True,
        save_checkpoint_on_start=False,
        enable_autocheckpoint=True,
        async_checkpointing=True,
        enable_tensorboard=False,
    )
    cfg = pyconfig.initialize(
        [
            "resume-drill",
            str(pinned / "configs/base.yml"),
            *[f"{k}={v}" for k, v in options.items()],
        ]
    )

    def manager():
        return ckpt.create_orbax_checkpoint_manager(
            uri + "/weights",
            True,
            True,
            cfg.checkpoint_period,
            enable_autocheckpoint=True,
        )

    with mesh:
        ref, interrupted = state(251, mesh), state(251, mesh)
        rep = NamedSharding(mesh, P())

        def target(i):
            return jax.make_array_from_callback(
                (), rep, lambda _: np.float32((i + 1) / 17)
            )

        m = manager()
        for i in range(6):
            update(ref, target(i))
            update(interrupted, target(i))
            ckpt.maybe_save_checkpoint(m, interrupted, cfg, None, i)
        ckpt.wait_until_finished(m)
        assert list(ckpt.all_steps(m)) == [2, 5]
        m.close()
        mh.sync_global_devices("q36-checkpoint-written")
        m = manager()
        resumed = state(999, mesh)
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
        if partial is not None or full is None:
            raise ValueError("Only full-state restore is acceptable")
        nnx.update(resumed, full["items"])
        equal(resumed, ref, 6)
        for i in range(6, 12):
            update(ref, target(i))
            update(resumed, target(i))
            ckpt.maybe_save_checkpoint(m, resumed, cfg, None, i)
        ckpt.maybe_save_checkpoint(m, resumed, cfg, None)
        ckpt.wait_until_finished(m)
        ids = list(ckpt.all_steps(m))
        assert ids == [2, 5, 8, 11]
        equal(resumed, ref, 12)
        m.close()
    result = dict(
        passed=True,
        fixture="small sharded NNX AdamW, not full Qwen",
        devices=128,
        workers=32,
        mesh=[16, 8],
        checkpoint_ids=ids,
        bit_exact_at_updates=[6, 12],
        data="synthetic arithmetic only",
        region="us-east5",
        prefix=uri,
    )
    if jax.process_index() == 0:
        a.proof.write_text(json.dumps(result, indent=2) + "\n")
    print("Distributed optimizer resume:", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

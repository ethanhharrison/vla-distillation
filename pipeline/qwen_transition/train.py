"""Four-view Qwen3.6 SFT on a verified regional TPU slice, using pinned MaxText."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from pipeline.transition_labels.records import checked_bucket
from .dataset import BATCH
from .example import HEIGHT, WIDTH, PAD_TOKEN_ID, REVISION, patch_layout
from .vision_parity import RELEASED_PROFILE, profile_id, vision_profile

NUMERICS = {
    "native": dict(attention="flash", float32_gate_logits=False),
    "router-f32": dict(attention="flash", float32_gate_logits=True),
    "router-f32-highest": dict(
        attention="flash", float32_gate_logits=True, matmul_precision="highest"
    ),
    "dot-diagnostic": dict(attention="dot_product", float32_gate_logits=False),
}


def math_signature(config, vision=RELEASED_PROFILE):
    return dict(
        attention=str(config.attention),
        float32_router=bool(config.float32_gate_logits),
        matmul_precision=getattr(
            config.matmul_precision, "value", config.matmul_precision
        ),
        gdn="tokamax" if config.use_tokamax_gdn else "jax",
        vision=profile_id(vision),
    )


def forward_placement(devices, slices, expert, length, batch, remat):
    return dict(
        devices=devices,
        slices=slices,
        expert=expert,
        seq_len=length,
        batch=batch,
        remat=remat,
    )


def verify_forward_gate(g, signature, placement, reference_sha):
    if not (
        g.get("passed") is True
        and g.get("hf_revision") == REVISION
        and g.get("platform") == "tpu"
        and g.get("batch_protocol") == "real-minibatch-causal-v2"
        and g.get("math") == signature
        and g.get("placement") == placement
        and g.get("reference_sha256") == reference_sha
    ):
        raise ValueError("Missing, failed or mismatched numerical/placement reference")


def verify_final_training_check(check, signature, placement, tiles, manifest_sha):
    expected = dict(
        **placement,
        hf_revision=REVISION,
        math=signature,
        gdn_kernel=signature["gdn"],
        tiles=tiles,
        manifest_sha256=manifest_sha,
    )
    if (
        check.get("passed") is not True
        or check.get("qualification_only") is not False
        or check.get("step", 0) < 10
        or any(check.get(k) != v for k, v in expected.items())
    ):
        raise ValueError(
            "Require ten real updates on this frozen manifest and placement"
        )


def splash_tiles(length):
    if length < 128 or length % 128:
        raise ValueError("Max sequence length must be a positive multiple of 128")
    block = math.gcd(length, 512)
    return {
        "sa_block_" + suffix: block
        for suffix in (
            "q",
            "kv",
            "kv_compute",
            "q_dkv",
            "kv_dkv",
            "kv_dkv_compute",
            "q_dq",
            "kv_dq",
        )
    }


UPSTREAM = {
    "layers/embeddings.py": "17f7026d4dd15a279d323fbd20b84ba8749deb95b99f6fe62f1c3566dc296bd3",
    "models/qwen3_5_vision.py": "54da042d0062241f9c343e7b0e9deb2eeaa6752fe10691142b6c4b9c809bb213",
    "layers/encoders.py": "721e9a6bea26b66c29cfea87b27ae4f5f8def6565cba2bcb96db96f2f2b72d89",
    "trainers/pre_train/train.py": "65fa91e9f29ebe5b331f9f5b8cb4e93db2551ed0b1eadbd6dbba746d3c205e25",
    "utils/maxtext_utils.py": "1b15b4d9caf07f8c439db4a369d168fbcd0b414b46cffbdcf99a29260fddec4a",
    "common/checkpointing.py": "6538dfb54239533effc1efd08e38d921d123043400dbdfe3bd9c5ca853fcd0ea",
    "common/metric_logger.py": "08d5b2c388471e7d88fe73680c154d7f451930bc10a87f5c766a3269971af535",
    "input_pipeline/input_pipeline_interface.py": "0726e603fcfa05dbec4516a2d77f53e22a3bc960d67cad444fa903396f03b568",
    "models/qwen3.py": "3d9db029aba2018e975d3be4e6f0f367256f31115954d131802b90f99d615fbc",
}


def pin_root():
    import maxtext

    root = Path(maxtext.__file__).resolve().parent
    for name, sha in UPSTREAM.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != sha:
            raise RuntimeError("Unqualified MaxText revision for " + name)
    return root


def vision_interface():
    import jax.numpy as jnp
    from maxtext.layers.encoders import VisionEncoder

    native = VisionEncoder.__call__

    def four(self, input_images, *args, **kwargs):
        if input_images.dtype == jnp.uint8:
            if self.config.freeze_vision_encoder_params:
                raise ValueError("Vision encoder must be trainable")
            input_images = patch_layout(input_images, jnp)
        return native(self, input_images, *args, **kwargs)

    VisionEncoder.__call__ = four


def integrate(manifest, tok, cache, qualification=None, *, manifest_sha=None):
    import jax
    import jax.numpy as jnp
    from maxtext.common import checkpointing, metric_logger
    from maxtext.input_pipeline import input_pipeline_interface
    from maxtext.utils import maxtext_utils, sharding, train_utils
    from maxtext.trainers.pre_train import train
    from .loader import Batches
    from .metrics_io import split_eval_upload

    if qualification and (not manifest_sha or len(manifest_sha) != 64):
        raise ValueError("Qualification must identify the verified manifest bytes")

    metric_logger.MetricLogger.write_metrics_for_gcs = split_eval_upload(
        metric_logger.MetricLogger.write_metrics_for_gcs,
        metric_logger._prepare_metrics_for_json,
        metric_logger.gcs_utils.upload_blob,
    )

    shaped = maxtext_utils.get_shaped_batch

    def shapes(config, batch_sharding=None, is_eval=False):
        result = shaped(config, batch_sharding, is_eval)
        result["images"] = jax.ShapeDtypeStruct(
            (BATCH, 4, HEIGHT, WIDTH, 3), jnp.uint8, sharding=batch_sharding
        )
        return result

    maxtext_utils.get_shaped_batch = shapes
    # The identical prefix has no target labels. Keep its full backbone and KV
    # gradients, but do not project its first 640 positions into 248,320 logits.
    # Align the slice to the TPU tile size and preserve the first answer predictor.
    offset = (manifest["prefix_tokens"] - 1) // 128 * 128
    native_loss = train.vocab_tiling_nnx_loss

    def answer_head(model, hidden, data, config, is_train):
        targets = {k: data[k][:, offset:] for k in ("targets", "targets_segmentation")}
        return native_loss(model, hidden[:, offset:], targets, config, is_train)

    train.vocab_tiling_nnx_loss = answer_head

    def loaders(config, mesh, *_, **__):
        spec = sharding.get_input_data_sharding(config, mesh)
        if any(x is not None for x in spec.spec[1:]):
            raise ValueError("Only batch sharding for input")
        return tuple(
            Batches(manifest, tok, cache, mesh, spec, f, config.max_target_length)
            for f in ("train", "val")
        )

    input_pipeline_interface.create_data_iterator = loaders
    native_initial = maxtext_utils.setup_training_state

    def require_pretrained(*args, **kwargs):
        loaded = native_initial(*args, **kwargs)
        if not loaded[-1]:
            raise RuntimeError(
                "Neither initial checkpoint nor full training state was restored"
            )
        from flax import nnx

        # Orbax must deliver FP32 trainable masters, not BF16 leaves whose
        # small Adam updates silently round away. This inspects no host values.
        params = loaded[0]["model"].filter(nnx.Param).to_pure_dict()
        leaves = jax.tree_util.tree_leaves(params)
        total = sum(v.size for v in leaves)
        if not 34_000_000_000 < total < 37_000_000_000 or any(
            v.dtype != jnp.float32 for v in leaves
        ):
            from collections import Counter

            raise ValueError(
                f"Unexpected trainable parameter count/dtypes: {total}, {Counter(str(v.dtype) for v in leaves)}"
            )
        print(f"Verified {total:,} FP32 trainable parameters", flush=True)
        return loaded

    maxtext_utils.setup_training_state = require_pretrained
    setup = train_utils.setup_train_loop

    def restored(*args, **kwargs):
        result = setup(*args, **kwargs)
        iterator = result[6]
        state = result[-1]
        iterator.seek(train.get_first_step(result[3], state))
        return result

    train_utils.setup_train_loop = restored
    save = checkpointing.maybe_save_checkpoint
    finished_at = []

    def milestones(manager, state, config, it, step=None):
        if qualification and step is not None:
            from flax import nnx

            # Upstream host dispatch time is asynchronous. Include data delivery
            # and all device work, not just time the host needed to enqueue it.
            jax.block_until_ready(nnx.state(state))
            finished_at.append(time.perf_counter())
        if qualification and step is not None and int(step) + 1 == config.steps:
            from .probes import adam_groups
            from jax.experimental import multihost_utils

            probes = adam_groups(state)
            keys = sorted(probes)
            values = np.asarray(
                multihost_utils.process_allgather(
                    np.array([probes[k]["local_sample_max"] for k in keys])
                )
            )
            maxima = values.reshape(-1, len(keys)).max(axis=0)
            passed = bool(np.isfinite(values).all() and (maxima > 0).all())
            gaps = (
                np.asarray(multihost_utils.process_allgather(np.diff(finished_at)))
                .reshape(-1, len(finished_at) - 1)
                .max(axis=0)
            )
            steady = gaps[1:]
            info = dict(
                passed=passed,
                hf_revision=REVISION,
                manifest_sha256=manifest_sha,
                qualification_only=manifest["qualification_only"],
                batch=config.global_batch_size_to_train_on,
                devices=jax.device_count(),
                slices=config.num_slices,
                expert=config.ici_expert_parallelism,
                tiles=config.num_vocab_tiling,
                seq_len=config.max_target_length,
                remat=config.remat_policy,
                gdn_kernel="tokamax" if config.use_tokamax_gdn else "jax",
                math=math_signature(config),
                step=config.steps,
                adam_first_moment_max=dict(zip(keys, maxima.tolist(), strict=True)),
                synchronized_step_seconds=gaps.tolist(),
                unprofiled_median_seconds=(
                    float(np.median(steady))
                    if len(steady) and not config.profiler
                    else None
                ),
            )
            if jax.process_index() == 0:
                qualification.write_text(json.dumps(info, indent=2) + "\n")
            if not passed:
                raise ValueError(
                    "A full-SFT component had no finite first-moment update"
                )
        # Upstream checkpoint ids are zero based; optimizer.step counts updates.
        if (
            manager is not None
            and step is not None
            and (int(step) + 1) % manifest["half_steps"] == 0
        ):
            return save(
                manager, state, config, it
            )  # forced, waited, restartable, full state
        return save(manager, state, config, it, step)

    checkpointing.maybe_save_checkpoint = milestones


def reference_controls(ref, first):
    ids = ref["inputs"]
    live = ref["inputs_segmentation"].astype(bool)
    later = live & (np.arange(len(ids)) > first)
    if not live[first] or live.all() or len(np.unique(ids[later])) < 2:
        raise ValueError("Reference must have a real answer suffix and masked padding")
    suffix, padding = ids.copy(), ids.copy()
    suffix[later] = np.roll(ids[later], 1)
    padding[~live] = ids[later][0]
    if np.array_equal(ids, padding):
        raise ValueError("Padding control must change the actual input")
    return {
        0: ref,
        BATCH - 1: ref,
        1: {**ref, "inputs": suffix},
        BATCH - 2: {**ref, "inputs": padding},
    }


def mix_reference(loader, replacements):
    arrays = loader.host_batch(0)
    keys = ("inputs", "inputs_position", "inputs_segmentation", "images")
    for lane, reference in replacements.items():
        if lane in loader.lanes:
            i = loader.lanes.index(lane)
            for k in keys:
                if arrays[k].shape[1:] != reference[k].shape:
                    raise ValueError("Reference shape differs from the real batch")
                arrays[k][i] = reference[k]
    return loader.distribute({k: arrays[k] for k in keys})


def compare(config, gold, report, batch=BATCH, data=None, *, vision=RELEASED_PROFILE):
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from flax.linen import partitioning
    from maxtext.utils import model_creation_utils, maxtext_utils
    from scipy.special import log_softmax

    if data is not None and vision != RELEASED_PROFILE:
        raise ValueError("Production forward tests require the released vision profile")

    mesh = maxtext_utils.get_mesh_from_config(config)
    model = model_creation_utils.from_pretrained(config, mesh=mesh, model_mode="train")
    graph, state = nnx.split(model)
    z = np.load(gold)
    length = config.max_target_length

    def resize(x, fill=0):
        if len(x) > length:
            raise ValueError("Reference longer than qualification context")
        return np.pad(
            x, [(0, length - len(x))] + [(0, 0)] * (x.ndim - 1), constant_values=fill
        )

    keys = ("inputs", "inputs_position", "inputs_segmentation", "images")
    ref_input = dict(
        inputs=resize(
            z["inputs"], data[1].pad_token_id if data is not None else PAD_TOKEN_ID
        ),
        inputs_position=resize(z["inputs_position"]),
        inputs_segmentation=resize(z["inputs_segmentation"]),
        images=z["rgb"],
    )
    if data is None:
        if batch != 1:
            raise ValueError("Multi-example parity requires the actual input loader")
        inputs = {k: v[None] for k, v in ref_input.items()}
        lanes = [0]
    else:
        from maxtext.utils import sharding
        from .loader import Batches

        manifest, tokenizer, cache = data
        files, count = [], 0
        for f in manifest["files"]["train"]:
            files.append(f)
            count += f["n"]
            if count >= 2 * BATCH:
                break
        if batch != BATCH or count < 2 * BATCH:
            raise ValueError("Need a real, non-padded training minibatch for parity")
        spec = sharding.get_input_data_sharding(config, mesh)
        loader = Batches(
            {"files": {"train": files}}, tokenizer, cache, mesh, spec, "train", length
        )
        controls = reference_controls(ref_input, int(z["positions"][0]))
        inputs = mix_reference(loader, controls)
        loader.pool.shutdown()
        loader.prefetch.shutdown()
        lanes = list(controls)

    from functools import partial

    @partial(
        jax.jit,
        out_shardings=jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )
    def step(st, ids, pos, seg, rgb):
        with mesh, partitioning.axis_rules(config.logical_axis_rules):
            logits = nnx.merge(graph, st)(
                decoder_input_tokens=ids,
                decoder_positions=pos,
                decoder_segment_ids=seg,
                encoder_images=rgb,
                enable_dropout=False,
            )
            return logits[jnp.asarray(lanes)[:, None], z["positions"][None, :]].astype(
                jnp.float32
            )

    with mesh, partitioning.axis_rules(config.logical_axis_rules):
        got = np.asarray(step(state, *(inputs[k] for k in keys)))
    ref = z["logits"].astype(np.float64)
    g = log_softmax(got.astype(np.float64), axis=-1)
    r = log_softmax(ref, axis=-1)
    kl = np.sum(np.exp(r) * (r - g), axis=-1)
    tops = np.argmax(got, axis=-1) == np.argmax(ref, axis=-1)
    comparable = np.ones_like(kl, dtype=bool)
    invariance = {}
    if data is not None:
        # Row 1 has a different true answer *after* the first scoring position.
        # Rows 255 and 254 must preserve all scored positions (copy / changed padding).
        comparable[lanes.index(1), 1:] = False
        for lane, name in (
            (BATCH - 1, "copy"),
            (1, "future_answer"),
            (BATCH - 2, "padding"),
        ):
            i = lanes.index(lane)
            d = np.sum(np.exp(g[0]) * (g[0] - g[i]), axis=-1)
            invariance[name] = d[comparable[i]].tolist()

    def masked(x):
        return [
            [v if good else None for v, good in zip(row, mask, strict=True)]
            for row, mask in zip(x.tolist(), comparable, strict=True)
        ]

    labels = z["targets"][z["positions"]]
    idx = np.arange(len(labels))
    info = dict(
        hf_revision=REVISION,
        reference_sha256=hashlib.sha256(gold.read_bytes()).hexdigest(),
        placement=forward_placement(
            jax.device_count(),
            config.num_slices,
            config.ici_expert_parallelism,
            length,
            batch,
            config.remat_policy,
        ),
        platform=jax.devices()[0].platform,
        gdn_kernel="tokamax" if config.use_tokamax_gdn else "jax",
        batch_protocol="real-minibatch-causal-v2" if data is not None else "single-cpu",
        reference_lanes=lanes,
        kl=kl[0].tolist(),
        kl_per_lane=masked(kl),
        invariance_kl=invariance,
        top1=tops[0].tolist(),
        top1_per_lane=masked(tops),
        reference_token_nll=(-r[idx, labels]).tolist(),
        target_token_nll=masked(-g[:, idx, labels]),
        math=math_signature(config, vision),
        passed=bool(
            np.isfinite(kl).all()
            and kl[comparable].max() < 0.025
            and all(np.isfinite(x).all() and max(x) < 1e-4 for x in invariance.values())
        ),
    )
    if jax.process_index() == 0:
        report.write_text(json.dumps(info, indent=2) + "\n")
    print("HF/MAXTEXT REFERENCE", info, flush=True)
    if not info["passed"]:
        raise ValueError("Cross-framework multimodal logits differ")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["gold", "qualify", "train"])
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--initial", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--devices", type=int, required=True)
    p.add_argument("--slices", type=int, default=1)
    p.add_argument("--expert", type=int, choices=[1, 2, 4, 8, 16], default=8)
    p.add_argument("--tiles", type=int, choices=[1, 2, 4], default=2)
    p.add_argument("--remat", choices=("full", "minimal", "none"), default="full")
    p.add_argument("--gdn-kernel", choices=("jax", "tokamax"), default="jax")
    p.add_argument("--numerics", choices=tuple(NUMERICS), default="router-f32")
    p.add_argument("--steps", type=int, default=10, help="Qualification only")
    p.add_argument("--cache", type=Path, default=Path("/tmp/droid-q36-shards"))
    p.add_argument("--gold", type=Path)
    p.add_argument("--gate", type=Path)
    p.add_argument(
        "--training-check",
        type=Path,
        help="Real-data backward/mesh qualification record",
    )
    p.add_argument("--trace", action="store_true")
    run(p.parse_args())


@vision_profile(RELEASED_PROFILE)
def run(a):
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[key] = "1"
    if hashlib.sha256(a.manifest.read_bytes()).hexdigest() != a.manifest_sha256:
        raise ValueError("Manifest hash mismatch")
    m = json.loads(a.manifest.read_text())
    if m["hf_revision"] != REVISION or m["batch"] != BATCH or a.slices not in (1, 2):
        raise ValueError("Unverified model or mesh")
    for uri in [
        a.initial,
        a.output,
        *[x["uri"] for f in m["files"].values() for x in f],
    ]:
        u = urlsplit(uri)
        if u.scheme != "gs" or u.netloc != "pranav-us-east5":
            raise ValueError("All cloud paths must be regional East5")
        checked_bucket(u.netloc)
    if a.mode == "train" and (
        m["qualification_only"]
        or not a.gate
        or not json.loads(a.gate.read_text()).get("passed")
    ):
        raise ValueError(
            "Production requires final dataset and passing numerical qualification"
        )
    if a.mode == "gold" and (not a.gate or not a.gold):
        raise ValueError("Missing full-vocabulary reference")
    if a.mode != "gold":
        if not a.gate or not a.training_check:
            raise ValueError("Both verification records are required")
        g = json.loads(a.gate.read_text())
        profile = NUMERICS[a.numerics]
        signature = dict(
            attention=profile["attention"],
            float32_router=profile["float32_gate_logits"],
            matmul_precision=profile.get("matmul_precision", "default"),
            gdn=a.gdn_kernel,
            vision=profile_id(RELEASED_PROFILE),
        )
        if not a.gold or a.numerics == "dot-diagnostic":
            raise ValueError(
                "Missing reference or diagnostic-only numerical configuration"
            )
        verify_forward_gate(
            g,
            signature,
            forward_placement(
                a.devices, a.slices, a.expert, m["seq_len"], BATCH, a.remat
            ),
            hashlib.sha256(a.gold.read_bytes()).hexdigest(),
        )
        if a.mode == "train":
            check = json.loads(a.training_check.read_text())
            verify_final_training_check(
                check,
                signature,
                forward_placement(
                    a.devices, a.slices, a.expert, m["seq_len"], BATCH, a.remat
                ),
                a.tiles,
                a.manifest_sha256,
            )
    if a.mode == "qualify" and m["windows"] < 2048:
        raise ValueError("Need >=2,048 real samples for throughput qualification")
    from maxtext.trainers.pre_train import train
    from transformers import AutoTokenizer

    root = pin_root()
    vision_interface()
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    integrate(
        m,
        tok,
        a.cache,
        a.training_check if a.mode == "qualify" else None,
        manifest_sha=a.manifest_sha256,
    )
    steps = m["steps"] if a.mode == "train" else min(a.steps, m["steps"])
    if (
        BATCH % a.devices != 0
        or a.devices % a.slices != 0
        or (a.devices // a.slices) % a.expert != 0
    ):
        raise ValueError("Invalid mesh for batch 256")
    overrides = training_options(a, m, steps)
    argv = [
        "qwen_transition",
        str(root / "configs" / "base.yml"),
        *[f"{k}={v}" for k, v in overrides.items() if v != ""],
    ]
    config, recorder = train.initialize(argv)
    import jax

    if (
        jax.device_count() != a.devices
        or config.global_batch_size_to_train_on != BATCH
        or config.num_slices != a.slices
        or config.freeze_vision_encoder_params
    ):
        raise RuntimeError(
            "Observed topology or effective global batch differs from the approved placement"
        )
    if a.mode == "gold":
        compare(config, a.gold, a.gate, data=(m, tok, a.cache))
        return
    train.get_train_func(config, recorder, argv)()


def training_options(a, m, steps):
    return dict(
        model_name="qwen3.5-35b-a3b",
        use_multimodal=True,
        use_sft=True,
        sft_train_on_completion_only=True,
        freeze_vision_encoder_params=False,
        scan_layers=True,
        enable_dropout=False,
        **NUMERICS[a.numerics],
        **splash_tiles(m["seq_len"]),
        attention_type="global",
        packing=False,
        dataset_type="synthetic",
        reuse_example_batch=False,
        tokenizer_type="huggingface",
        tokenizer_path=str(a.tokenizer),
        base_output_directory=a.output,
        run_name=a.name,
        load_parameters_path=a.initial,
        hardware="tpu",
        dtype="bfloat16",
        dtype_mm="bfloat16",
        weight_dtype="float32",
        mu_dtype="float32",
        max_target_length=m["seq_len"],
        per_device_batch_size=BATCH // a.devices,
        gradient_accumulation_steps=1,
        opt_type="adamw",
        ici_fsdp_parallelism=-1,
        ici_expert_parallelism=a.expert,
        dcn_data_parallelism=a.slices,
        sparse_matmul=True,
        megablox=True,
        capacity_factor=-1.0,
        load_balance_loss_weight=0.0,
        remat_policy=a.remat,
        use_tokamax_gdn=a.gdn_kernel == "tokamax",
        num_vocab_tiling=1 if a.mode == "gold" else a.tiles,
        learning_rate=1e-5,
        adam_b1=0.9,
        adam_b2=0.95,
        adam_eps=1e-8,
        adam_weight_decay=0.01,
        warmup_steps_fraction=0.03,
        learning_rate_final_fraction=0.1,
        gradient_clipping_threshold=1.0,
        steps=steps,
        learning_rate_schedule_steps=steps,
        checkpoint_period=100000000,
        enable_checkpointing=(a.mode == "train"),
        enable_autocheckpoint=(a.mode == "train"),
        save_checkpoint_on_start=False,
        save_checkpoint_on_completion=(a.mode == "train"),
        async_checkpointing=True,
        eval_interval=m["half_steps"]
        if a.mode == "train"
        else (steps if a.mode == "qualify" else -1),
        eval_start_step=(m["half_steps"] if a.mode == "train" else steps) - 1,
        eval_steps=(sum(x["n"] for x in m["files"]["val"]) + BATCH - 1) // BATCH,
        log_period=1 if a.mode != "train" else 10,
        gcs_metrics=True,
        profiler="xplane" if a.trace else "",
        skip_first_n_steps_for_profiler=3,
        profiler_steps=3,
    )


if __name__ == "__main__":
    main()

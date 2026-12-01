"""Independent single-example CPU test of the converted checkpoint. Never submits a TPU job."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from maxtext.configs import pyconfig
from .train import compare, pin_root, vision_interface
from .vision_parity import PROFILES, RELEASED_PROFILE, vision_profile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("gold", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--length", type=int, default=1024)
    p.add_argument("--layer-trace", type=Path)
    p.add_argument(
        "--vision-profile",
        choices=PROFILES,
        default=RELEASED_PROFILE,
        help="Isolate source-framework vision implementation differences",
    )
    p.add_argument(
        "--full-precision",
        action="store_true",
        help="Match an explicitly FP32 HF diagnostic",
    )
    p.add_argument(
        "--router-f32", action="store_true", help="Use the production router precision"
    )
    a = p.parse_args()
    for f in (a.checkpoint / "_METADATA", a.gold):
        if not f.is_file():
            raise ValueError(f"Missing local input {f}")
    dtype = "float32" if a.full_precision else "bfloat16"
    trace = nullcontext()
    with np.load(a.gold) as ref:
        if str(ref.get("hf_compute_dtype", "bfloat16")) != dtype:
            raise ValueError("HF and JAX diagnostic compute dtypes differ")
        if a.length % 128 or a.length < len(ref["inputs"]):
            raise ValueError(
                "The diagnostic context must fit all real reference tokens"
            )
        if a.layer_trace:
            from .layer_probe import Trace, jax_layers, positions

            trace = jax_layers(
                Trace(a.layer_trace, positions(ref["inputs"], ref["positions"]))
            )
    root = pin_root()
    vision_interface()
    cfg = pyconfig.initialize(
        [
            "cpu_reference",
            str(root / "configs" / "base.yml"),
            "run_name=cpu_reference",
            "base_output_directory=" + str(a.report.parent),
            "model_name=qwen3.5-35b-a3b",
            "use_multimodal=true",
            "freeze_vision_encoder_params=false",
            "hardware=cpu",
            "skip_jax_distributed_system=true",
            f"max_target_length={a.length}",
            "per_device_batch_size=1",
            "attention=dot_product",
            f"float32_gate_logits={a.router_f32 or a.full_precision}",
            "sparse_matmul=false",
            "megablox=false",
            "packing=false",
            f"dtype={dtype}",
            f"dtype_mm={dtype}",
            f"weight_dtype={dtype}",
            *(["matmul_precision=highest"] if a.full_precision else []),
            "scan_layers=true",
            "num_vocab_tiling=1",
            "steps=1",
            "load_parameters_path=" + str(a.checkpoint),
        ]
    )
    with trace, vision_profile(a.vision_profile):
        compare(cfg, a.gold, a.report, batch=1, vision=a.vision_profile)


if __name__ == "__main__":
    main()

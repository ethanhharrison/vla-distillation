"""Independent single-example CPU test of the converted checkpoint. Never submits a TPU job."""

import argparse
from pathlib import Path

import numpy as np
from maxtext.configs import pyconfig
from .train import compare, pin_root, vision_interface


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("gold", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--length", type=int, default=1024)
    p.add_argument(
        "--router-f32", action="store_true", help="Use the production router precision"
    )
    a = p.parse_args()
    for f in (a.checkpoint / "_METADATA", a.gold):
        if not f.is_file():
            raise ValueError(f"Missing local input {f}")
    with np.load(a.gold) as ref:
        if a.length % 128 or a.length < len(ref["inputs"]):
            raise ValueError(
                "The diagnostic context must fit all real reference tokens"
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
            f"float32_gate_logits={a.router_f32}",
            "sparse_matmul=false",
            "megablox=false",
            "packing=false",
            "weight_dtype=bfloat16",
            "scan_layers=true",
            "num_vocab_tiling=1",
            "steps=1",
            "load_parameters_path=" + str(a.checkpoint),
        ]
    )
    compare(cfg, a.gold, a.report, batch=1)


if __name__ == "__main__":
    main()

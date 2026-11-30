"""Independent single-example CPU test of the converted checkpoint. Never submits a TPU job."""

import argparse
from pathlib import Path
from maxtext.configs import pyconfig
from .train import compare, pin_root, vision_interface


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("gold", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    for f in (a.checkpoint / "_METADATA", a.gold):
        if not f.is_file():
            raise ValueError(f"Missing local input {f}")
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
            "max_target_length=1024",
            "per_device_batch_size=1",
            "attention=dot_product",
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

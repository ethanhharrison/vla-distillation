"""Cross-compile the actual four-view optimizer step from shape structs; no TPU grant or GCS."""

import argparse
import json
from pathlib import Path

from .train import integrate, pin_root, training_options, vision_interface


def main():
    from maxtext.trainers.pre_train import train_compile

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--devices", type=int, choices=(64, 128, 256), required=True)
    p.add_argument("--slices", type=int, choices=(1, 2), default=1)
    p.add_argument("--expert", type=int, default=8)
    p.add_argument("--tiles", type=int, default=2)
    a = p.parse_args()
    m = json.loads(a.manifest.read_text())
    if not a.output.is_absolute() or not a.tokenizer.is_dir():
        raise ValueError("AOT expects campus files only")
    a.mode = "qualify"
    a.initial = ""
    a.name = "aot"
    a.trace = False
    a.output.mkdir(parents=True, exist_ok=True)
    opts = training_options(a, m, 10)
    opts.update(
        compile_topology=f"v5p-{2 * a.devices // a.slices}",
        compile_topology_num_slices=a.slices,
        skip_jax_distributed_system=True,
        enable_tensorboard=False,
        gcs_metrics=False,
    )
    root = pin_root()
    vision_interface()
    integrate(m, None, None)
    train_compile.main(
        [
            "aot",
            str(root / "configs" / "base.yml"),
            *[f"{k}={v}" for k, v in opts.items() if v != ""],
        ]
    )


if __name__ == "__main__":
    main()

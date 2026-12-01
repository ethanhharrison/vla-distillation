"""Cross-compile the actual four-view optimizer step from shape structs; no TPU grant or GCS."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .train import NUMERICS, integrate, pin_root, training_options, vision_interface
from .vision_parity import RELEASED_PROFILE, profile_id, vision_profile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--devices", type=int, choices=(32, 64, 128, 256), required=True)
    p.add_argument("--slices", type=int, choices=(1, 2), default=1)
    p.add_argument("--expert", type=int, default=8)
    p.add_argument("--tiles", type=int, default=2)
    p.add_argument("--remat", choices=("full", "minimal", "none"), default="full")
    p.add_argument("--gdn-kernel", choices=("jax", "tokamax"), default="jax")
    p.add_argument("--numerics", choices=tuple(NUMERICS), default="router-f32")
    p.add_argument(
        "--length", type=int, help="Optional longer, tile-aligned shape to compile"
    )
    run(p.parse_args())


@vision_profile(RELEASED_PROFILE)
def run(a):
    from maxtext.trainers.pre_train import train_compile

    m = json.loads(a.manifest.read_text())
    if a.length:
        if a.length % 128 or a.length < m["max_actual_tokens"]:
            raise ValueError("Cannot truncate inputs")
        m["seq_len"] = a.length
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
    native = train_compile.jit_and_compile

    def inspect(*args, **kwargs):
        compiled = native(*args, **kwargs)
        stats = compiled.memory_analysis()
        cost = compiled.cost_analysis()
        text = compiled.as_text() or ""
        collectives = Counter(
            re.findall(
                r"\b(all-gather(?:-start|-done)?|all-to-all(?:-start|-done)?|all-reduce(?:-start|-done)?|reduce-scatter(?:-start|-done)?|collective-permute(?:-start|-done)?)\(",
                text,
            )
        )
        out = dict(
            devices=a.devices,
            slices=a.slices,
            expert=a.expert,
            tiles=a.tiles,
            length=m["seq_len"],
            remat=a.remat,
            gdn_kernel=a.gdn_kernel,
            numerics=a.numerics,
            vision=profile_id(RELEASED_PROFILE),
            peak_bytes=stats.peak_memory_in_bytes,
            temporary_bytes=stats.temp_size_in_bytes,
            argument_bytes=stats.argument_size_in_bytes,
            flops=cost.get("flops"),
            collective_ops=dict(collectives),
            hlo_chars=len(text),
        )
        (a.output / "compile.json").write_text(json.dumps(out, indent=2) + "\n")
        return compiled

    train_compile.jit_and_compile = inspect
    train_compile.main(
        [
            "aot",
            str(root / "configs" / "base.yml"),
            *[f"{k}={v}" for k, v in opts.items() if v != ""],
        ]
    )


if __name__ == "__main__":
    main()

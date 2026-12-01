"""Independent HF processor and BF16 logit references on real four-view examples."""

import argparse
import hashlib
import io
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.transition_labels.common import lines
from pipeline.transition_labels.data import SLOTS
from .example import HEIGHT, WIDTH, Tokens, canonical, messages, patch_layout, pixels


def archive_example(shard, sha256, sample_id):
    import pyarrow.parquet as pq

    with shard.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != sha256:
            raise ValueError("Parquet bytes do not match the pinned archive")
    rows = pq.read_table(
        shard, columns=["id", "answer", *SLOTS], filters=[("id", "=", sample_id)]
    ).to_pylist()
    if len(rows) != 1:
        raise ValueError("Expected exactly one matching archived example")
    row = rows[0]
    return sample_id, canonical(row["answer"]), {s: row[s] for s in SLOTS}


def pilot_example(pilot, index):
    queries = list(lines(pilot / "query" / "samples.jsonl"))
    if not 0 <= index < len(queries):
        raise ValueError("No such frozen pilot example")
    query = queries[index]
    result = next(
        r
        for f in (pilot / "results").glob("tr*.json")
        if (r := json.loads(f.read_text()))["id"] == query["id"]
        and r["model"] == "gpt-6.1-terra"
    )
    jpeg = {
        s: (pilot / "query" / query["images"][s]["path"]).read_bytes() for s in SLOTS
    }
    return query["id"], canonical(result["label"]), jpeg


def score_positions(prefix_length, used, extra=()):
    indices = sorted({prefix_length - 1, prefix_length + 5, used - 1, *extra})
    if any(i < prefix_length - 1 or i >= used for i in indices):
        raise ValueError("A logit probe would score a prompt or padding position")
    return indices


def padded_student_inputs(args, used, length, pad_id):
    import torch.nn.functional as F

    if length % 128 or length < used:
        raise ValueError("Padding control must fit all real causal inputs")
    out = dict(args)
    for key, fill in (
        ("input_ids", pad_id),
        ("attention_mask", 0),
        ("mm_token_type_ids", 0),
    ):
        if args[key].shape != (1, used + 1):
            raise ValueError("Expected one HF reference ending in EOS")
        # The last answer token predicts EOS; EOS itself is not a student input.
        out[key] = F.pad(args[key][:, :used], (0, length - used), value=fill)
    return out


def main():
    import torch
    from transformers import (
        AutoProcessor,
        AutoConfig,
        Qwen3_5MoeForConditionalGeneration,
    )
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeModel

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf", type=Path, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--pilot", type=Path)
    src.add_argument("--archive-shard", type=Path)
    p.add_argument("--archive-sha256")
    p.add_argument("--sample-id")
    p.add_argument("--also-score", type=int, action="append", default=[])
    p.add_argument(
        "--layer-trace",
        type=Path,
        help="Optional CPU diagnostic, saves sampled residual activations",
    )
    p.add_argument(
        "--forward-pad-to",
        type=int,
        help="Diagnostic HF forward on the exact padded student input",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--query-index",
        type=int,
        default=None,
        help="Index into the frozen, held-out pilot examples",
    )
    p.add_argument("--logits", action="store_true")
    p.add_argument(
        "--full-precision",
        action="store_true",
        help="Diagnostic FP32 forward of the same original weights; not a BF16 qualification reference",
    )
    a = p.parse_args()
    if a.archive_shard is not None:
        if not (a.archive_sha256 and a.sample_id) or a.query_index is not None:
            p.error(
                "Archived examples require --archive-sha256 and --sample-id, not --query-index"
            )
        sample_id, answer, jpeg = archive_example(
            a.archive_shard, a.archive_sha256, a.sample_id
        )
    else:
        if a.archive_sha256 or a.sample_id:
            p.error("Archive identity options do not apply to a pilot")
        sample_id, answer, jpeg = pilot_example(a.pilot, a.query_index or 0)
    proc = AutoProcessor.from_pretrained(a.hf, local_files_only=True)
    tokens = Tokens(proc.tokenizer)
    views = [Image.open(io.BytesIO(jpeg[s])).convert("RGB") for s in SLOTS]
    text = proc.tokenizer.apply_chat_template(
        messages() + [{"role": "assistant", "content": answer}],
        tokenize=False,
        enable_thinking=False,
        add_generation_prompt=False,
    )
    assert text == tokens.text_prefix + answer + proc.tokenizer.eos_token + "\n"
    args = proc(text=[text[:-1]], images=views, return_tensors="pt")
    tgt = tokens.target_ids(answer)
    n = len(tokens.prefix) + len(tgt) - 1
    indices = torch.tensor(score_positions(len(tokens.prefix), n, a.also_score))
    example = tokens.make(tgt, n)
    ids = args["input_ids"]
    np.testing.assert_array_equal(ids[0, :-1], example["inputs"])
    np.testing.assert_array_equal(
        ids[0, len(tokens.prefix) :],
        example["targets"][example["targets_segmentation"].astype(bool)],
    )
    np.testing.assert_array_equal(
        args["image_grid_thw"], np.array([[1, HEIGHT // 16, WIDTH // 16]] * 4)
    )
    layout = patch_layout(pixels(jpeg)[None], np).reshape(args["pixel_values"].shape)
    np.testing.assert_allclose(layout, args["pixel_values"].numpy(), rtol=0, atol=3e-7)
    cfg = AutoConfig.from_pretrained(a.hf, local_files_only=True)
    with torch.device("meta"):
        meta = Qwen3_5MoeModel(cfg)
    pos, _ = meta.get_rope_index(
        ids, (ids == tokens.image_id).long(), args["image_grid_thw"]
    )
    np.testing.assert_array_equal(pos[:, 0, :-1].T, example["inputs_position"])
    print(
        "HF equivalence passed: all positions, targets, four image tensors; prefix",
        len(tokens.prefix),
        "target",
        len(tgt),
        "id",
        sample_id,
        flush=True,
    )
    if not a.logits:
        return
    if a.forward_pad_to is not None:
        args = padded_student_inputs(
            args, n, a.forward_pad_to, proc.tokenizer.pad_token_id
        )
    torch.set_num_threads(12)
    if a.full_precision:
        torch.set_float32_matmul_precision("highest")
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        a.hf,
        dtype=torch.float32 if a.full_precision else torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    trace = nullcontext()
    if a.layer_trace:
        from .layer_probe import Trace, hf_layers, positions

        trace = hf_layers(
            model, Trace(a.layer_trace, positions(example["inputs"], indices.numpy()))
        )
    with torch.inference_mode(), trace:
        logits = (
            model(**args, logits_to_keep=indices, use_cache=False)
            .logits[0]
            .float()
            .numpy()
        )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    extra = {} if a.forward_pad_to is None else {"hf_padded_length": a.forward_pad_to}
    if a.full_precision:
        extra["hf_compute_dtype"] = "float32"
    np.savez_compressed(
        a.out,
        positions=indices.numpy(),
        logits=logits,
        rgb=pixels(jpeg),
        **example,
        **extra,
    )
    print(
        "Saved full-vocabulary HF reference at response positions",
        indices.tolist(),
        a.out,
        flush=True,
    )


if __name__ == "__main__":
    main()

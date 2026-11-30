"""Independent HF processor and optional BF16 output-logit golden, on a real pilot item."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.transition_labels.common import lines
from pipeline.transition_labels.data import SLOTS
from .example import HEIGHT, WIDTH, Tokens, canonical, messages, patch_layout, pixels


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
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--query-index",
        type=int,
        default=0,
        help="Index into the frozen, held-out pilot examples",
    )
    p.add_argument("--logits", action="store_true")
    a = p.parse_args()
    proc = AutoProcessor.from_pretrained(a.hf, local_files_only=True)
    tokens = Tokens(proc.tokenizer)
    queries = list(lines(a.pilot / "query" / "samples.jsonl"))
    if not 0 <= a.query_index < len(queries):
        raise ValueError("No such frozen pilot example")
    query = queries[a.query_index]
    result = next(
        r
        for f in (a.pilot / "results").glob("tr*.json")
        if (r := json.loads(f.read_text()))["id"] == query["id"]
        and r["model"] == "gpt-6.1-terra"
    )
    answer = canonical(result["label"])
    jpeg = {
        s: (a.pilot / "query" / query["images"][s]["path"]).read_bytes() for s in SLOTS
    }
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
        query["id"],
        flush=True,
    )
    if not a.logits:
        return
    torch.set_num_threads(12)
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        a.hf, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).eval()
    indices = torch.tensor([len(tokens.prefix) - 1, len(tokens.prefix) + 5, n - 1])
    with torch.inference_mode():
        logits = (
            model(**args, logits_to_keep=indices, use_cache=False)
            .logits[0]
            .float()
            .numpy()
        )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out, positions=indices.numpy(), logits=logits, rgb=pixels(jpeg), **example
    )
    print(
        "Saved full-vocabulary HF reference at three response positions:",
        a.out,
        flush=True,
    )


if __name__ == "__main__":
    main()

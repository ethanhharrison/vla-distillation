"""The student sees four observed views, not teacher exemplars or robot metadata."""

import io
import json

import numpy as np
from PIL import Image

from pipeline.transition_labels.data import SLOTS
from pipeline.transition_labels.request import FIELDS, validate

REPO = "Qwen/Qwen3.6-35B-A3B"
REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
PAD_TOKEN_ID = 248044  # <|endoftext|> in this exact tokenizer revision
MAXTEXT = "5c79cad4a21afd3e7fc6ef9688e6fc56ce317a9e"
HEIGHT, WIDTH, PATCH, MERGE = 288, 512, 16, 2
TOKENS_PER_IMAGE = HEIGHT * WIDTH // (PATCH * MERGE) ** 2
INSTRUCTION = (
    "Describe the current robot scene and what visibly changed by the future frames. "
    "Use image-relative directions; distinguish wrist-camera motion from object motion. "
    "Do not infer an unseen action. Return JSON with current_scene (shoulder, wrist) "
    "and delta (gripper, scene_change, terminal_gripper_state, shoulder, wrist)."
)


def messages():
    content = [{"type": "text", "text": INSTRUCTION}]
    for slot in SLOTS:
        content.extend(
            [
                {"type": "text", "text": "\n" + slot.replace("_", " ") + ": "},
                {"type": "image"},
            ]
        )
    return [{"role": "user", "content": content}]


def canonical(answer):
    label = validate(json.loads(answer) if isinstance(answer, str) else answer)
    return json.dumps(
        {s: {k: label[s][k] for k in keys} for s, keys in FIELDS.items()},
        ensure_ascii=False,
        separators=(",", ":"),
    )


class Tokens:
    def __init__(self, tokenizer):
        self.t = tokenizer
        if tokenizer.pad_token_id != PAD_TOKEN_ID:
            raise ValueError("Unexpected pad ID for pinned Qwen tokenizer")
        raw = tokenizer.apply_chat_template(
            messages(),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        marker = "<|image_pad|>"
        if raw.count(marker) != 4 or not raw.endswith("<think>\n\n</think>\n\n"):
            raise ValueError("Unexpected non-thinking student chat template")
        self.text_prefix = raw
        self.prefix = tokenizer.encode(
            raw.replace(marker, marker * TOKENS_PER_IMAGE), add_special_tokens=False
        )
        self.image_id = tokenizer.convert_tokens_to_ids(marker)
        if self.prefix.count(self.image_id) != 4 * TOKENS_PER_IMAGE:
            raise ValueError("Vision placeholders were not tokenized atomically")
        self.positions = image_positions(self.prefix, self.image_id)
        self.base = int(self.positions.max()) + 1

    def target_ids(self, answer):
        answer = canonical(answer)
        if any(s in answer for s in self.t.all_special_tokens):
            raise ValueError("Reserved chat special token inside an annotation")
        ids = self.t.encode(answer, add_special_tokens=False)
        return ids + [self.t.eos_token_id]

    def make(self, targets, length):
        n = len(self.prefix)
        ids = self.prefix + list(targets)
        if not targets or targets[-1] != self.t.eos_token_id or len(ids) - 1 > length:
            raise ValueError(
                "Missing EOS or sequence will not fit: do not truncate a caption"
            )
        out = {
            k: np.zeros(length, np.int32)
            for k in (
                "inputs",
                "inputs_segmentation",
                "targets",
                "targets_position",
                "targets_segmentation",
            )
        }
        out["inputs_position"] = np.zeros((length, 3), np.int32)
        used = len(ids) - 1
        out["inputs"][:] = self.t.pad_token_id
        out["inputs"][:used] = ids[:-1]
        out["targets"][:used] = ids[1:]
        out["inputs_segmentation"][:used] = 1
        out["targets_segmentation"][n - 1 : used] = 1
        out["inputs_position"][:n] = self.positions
        out["inputs_position"][n:used] = np.arange(self.base, self.base + used - n)[
            :, None
        ]
        out["targets_position"][:used] = np.arange(1, used + 1)
        return out


def image_positions(tokens, image_id):
    """HF still-image M-RoPE, including distinct offsets between the four views."""
    pos = np.empty((len(tokens), 3), np.int32)
    i = 0
    base = 0
    h, w = HEIGHT // (PATCH * MERGE), WIDTH // (PATCH * MERGE)
    while i < len(tokens):
        if tokens[i] != image_id:
            pos[i] = base
            i += 1
            base += 1
            continue
        end = i + h * w
        if list(tokens[i:end]) != [image_id] * (h * w) or (
            end < len(tokens) and tokens[end] == image_id
        ):
            raise ValueError("Invalid number of tokens in image span")
        y, x = np.indices((h, w))
        pos[i:end] = (
            np.stack((np.zeros(h * w, np.int32), y.ravel(), x.ravel()), axis=-1) + base
        )
        i = end
        base += max(h, w)
    return pos


def pixels(row):
    views = []
    for key in SLOTS:
        with Image.open(io.BytesIO(row[key])) as im:
            if im.size != (WIDTH, HEIGHT):
                raise ValueError(
                    f"Unexpected native geometry {im.size}; do not silently resize"
                )
            views.append(np.asarray(im.convert("RGB"), np.uint8))
    return np.stack(views)


def patch_layout(x, xp):
    """Input B,4,H,W,3 uint8; output released HF patch order, not planar CHW.

    Duplicating stills along time happens on the accelerator inside the compiled
    vision forward, not on disk or between hosts/devices.
    """
    b, n, h, w, c = x.shape
    if (n, h, w, c) != (4, HEIGHT, WIDTH, 3):
        raise ValueError(x.shape)
    a = (x.astype(xp.float32) * (1.0 / 255.0) - 0.5) * 2.0
    a = a.reshape(
        b * n, h // (MERGE * PATCH), MERGE, PATCH, w // (MERGE * PATCH), MERGE, PATCH, c
    )
    a = xp.transpose(a, (0, 1, 4, 2, 5, 7, 3, 6))
    a = xp.broadcast_to(a[..., None, :, :], (*a.shape[:-2], 2, PATCH, PATCH))
    return a.reshape(b * n, 3, 2, h, w)

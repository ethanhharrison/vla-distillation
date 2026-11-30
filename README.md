# VLA Distillation

Tooling for building a language-instruction dataset from [DROID](https://droid-dataset.github.io/)
robot trajectories. Given a trajectory (stored as a TFRecord), the pipeline
samples frames along the trajectory and prompts a Vision-Language Model (VLM) to
propose natural-language instructions the robot could accomplish starting at each
sampled step.

For the two-view DROID labeling pipeline (current scene, then change after 30
retained steps), see [transition labels](pipeline/transition_labels/README.md).
It supports an offline data plan, a four-example model comparison, and the
OpenAI Batch API. It never sends the original task instruction.

For the budgeted three-source Terra campaign and four-image Qwen3.6 TPU
fine-tune, see the [dataset and training runbook](pipeline/qwen_transition/README.md).

## Project layout

```
vla-distillation/
├── configs/
│   ├── language_instruction/  # YAML multi-call Stage A configs
│   └── dense_description/     # YAML for dense change-of-state clips
├── scripts/
│   ├── summarize_language_instructions.py  # HTML report for Stage A runs
│   ├── summarize_dense_descriptions.py     # HTML report for dense-description runs
│   ├── prepare_subgoal_examples.py    # build a Stage B example set from a DROID episode
│   └── summarize_subgoal_images.py    # HTML contact sheet for a Stage B run
├── pipeline/
│   ├── language_instruction/   # Stage A: instruction generation
│   │   ├── trajectory.py       # decode a TFRecord into per-step camera frames
│   │   ├── vlm.py              # swappable VLM backends (OpenAI / Gemini / Dummy)
│   │   ├── prompts.py          # prompt template + response parsing
│   │   ├── pricing.py          # token accounting + approximate USD cost estimation
│   │   ├── generate.py         # single-call orchestration + CLI
│   │   └── pipeline.py         # multi-call YAML orchestration + CLI
│   ├── dense_description/      # dense change-of-state descriptions over clips
│   │   ├── prompts.py          # start/end-frame change prompt
│   │   └── generate.py         # clip splitting + VLM orchestration + CLI
│   └── subgoal_image/          # Stage B: instruction-conditioned subgoal images
│       ├── backends.py         # swappable image-edit backends (Gemini / OpenAI / real_future / dummy)
│       ├── prompts.py          # subgoal prompt templates
│       ├── generate.py         # orchestration + CLI
│       ├── edit.py             # one cached, budget-checked edit (shared with the eval harness)
│       └── {imaging,cache,cost}.py  # phash + 224 downscale, edit cache, $ ceiling
├── datasets/                   # downloaded TFRecords / RLDS (git-ignored)
└── outputs/                    # generated instructions, subgoal runs, frames (git-ignored)
```

## Setup

This project uses [uv](https://docs.astral.sh/uv/). Create the environment and
install dependencies:

```bash
uv venv
uv pip install \
  google-cloud-storage tqdm tensorflow tensorflow-datasets \
  openai google-genai python-dotenv pillow pyyaml
```

(`tensorflow-datasets` + `pillow` are used by Stage B's example prep; `pyyaml`
loads multi-call Stage A configs; the rest cover Stage A and downloads.)

Run any command in the environment with `uv run ...` (examples below).

### API keys

The VLM backends read credentials from environment variables. You can export
them directly or place them in a `.env` file at the project root (auto-loaded via
`python-dotenv`):

```bash
# .env
GEMINI_API_KEY=your-gemini-key      # or GOOGLE_API_KEY
OPENAI_API_KEY=your-openai-key
```

> Get a Gemini key from [Google AI Studio](https://aistudio.google.com/apikey).
> If you hit `API_KEY_SERVICE_BLOCKED`, make sure the **Generative Language API**
> is enabled for the key's project and the key has no conflicting API
> restrictions.

## 1. Download TFRecords

DROID TFRecords live in a Google Cloud Storage bucket. Downloading requires GCP
credentials — authenticate once with Application Default Credentials:

```bash
gcloud auth application-default login
```

Then download some records:

```bash
uv run python scripts/download_dataset.py
```

By default this downloads **3 randomly selected** success records from
`gs://pranav-us-east5/datasets/droid/success/` into `datasets/droid/success/`.

To change how many (or which) records are pulled, call `download_droid_records`
directly:

```bash
# Download 10 records (no shuffle = deterministic first 10)
uv run python -c "from scripts.download_dataset import download_droid_records; download_droid_records(10, shuffle=False)"
```

Arguments to `download_droid_records`:

| Argument       | Default                      | Description                              |
| -------------- | ---------------------------- | ---------------------------------------- |
| `num_records`  | (required)                   | Number of TFRecords to download.         |
| `bucket_name`  | `pranav-us-east5`            | GCS bucket to pull from.                 |
| `droid_folder` | `datasets/droid/success/`    | Folder prefix within the bucket.         |
| `shuffle`      | `True`                       | Randomly sample records before slicing.  |

### (Optional) Inspect a record

To see the structure of a TFRecord (feature names, types, sample values) and
dump the first frame of each camera to `images/`:

```bash
uv run python scripts/view_dataset.py
```

## 2. Generate language instructions

Walk a trajectory at a configurable step interval and prompt a VLM at each
sampled step:

```bash
uv run python -m pipeline.language_instruction.generate \
  datasets/droid/success/success-00188.tfrecord \
  --provider gemini \
  --step-interval 25 \
  --num-instructions 3 \
  --save-images
```

This writes a text file to `outputs/language_instructions/` and (with
`--save-images`) the queried frames to `outputs/language_instruction_images/<record>/`.

### Multi-call pipeline (YAML)

To run several independent generate calls on the same trajectory and merge their
verified instructions, use a YAML config:

```bash
uv run python -m pipeline.language_instruction.pipeline \
  --config configs/language_instruction/example_multi_call.yaml
```

Each entry under `calls` is a full Stage A generate (optional judge). Calls do
**not** share an avoid-list; results are merged and string-deduped by step.
Optional shared defaults live under `defaults:`. An `augment:` block can grow
the kept list after merge with paraphrases and noisy variants — set
`enabled: false` to skip.

Outputs go under `outputs/language_instructions/<record>_pipeline_<timestamp>/`
(`merged.txt` plus per-call dumps). Override with top-level `output:` or
`--output`.

### CLI options

| Flag                  | Default             | Description                                                        |
| --------------------- | ------------------- | ----------------------------------------------------------------- |
| `record`              | (required)          | Path to a `.tfrecord` file.                                        |
| `--provider`          | `gemini`            | VLM backend: `gemini`, `openai`, or `dummy`.                       |
| `--model`             | provider default    | Model name (e.g. `gpt-4o`, `gemini-2.0-flash`).                    |
| `--step-interval`     | `25`                | Sample and prompt every N steps of the trajectory.                |
| `--num-instructions`  | `3`                 | Number of candidate instructions to request per step.             |
| `--cameras`           | all three cameras   | Which camera image features to send to the VLM.                   |
| `--max-steps`         | `None`              | Only consider steps up to this index (useful for quick runs).     |
| `--example-index`     | `0`                 | Which example within the TFRecord to use.                          |
| `--output`            | auto-named          | Output `.txt` path.                                                |
| `--save-images`       | off                 | Save the camera frame(s) at each queried step.                    |
| `--image-dir`         | auto (per record)   | Where to save queried-step frames.                                 |
| `--judge`             | off                 | Score candidates with a VLM judge and drop low-scoring ones.       |
| `--judge-provider`    | `--provider`        | VLM backend for the judge.                                         |
| `--judge-model`       | provider default    | Model name for the judge.                                          |
| `--judge-threshold`   | `3`                 | Minimum judge score (1-5) required to keep an instruction.         |
| `--estimate-cost`     | off                 | Estimate the run's approximate USD cost from token usage.          |

The two most important knobs:

- **`--provider` / `--model`** — swap which VLM is used.
- **`--step-interval`** — how far apart (in trajectory steps) the sampled frames
  are. Nearby frames look nearly identical, so a larger interval yields more
  distinct scenes.

### Output format

Each run produces a text file summarizing the run configuration followed by the
per-step instructions (and, if `--save-images` is set, the saved frame paths):

```
record: datasets/droid/success/success-00188.tfrecord
provider: gemini
model: gemini-2.0-flash
step_interval: 25
...
============================================================
[step 0]
  - pick up the measuring tape
  - move the arm toward the drawer
  - open the top drawer
  (image) shoulder_image_1: outputs/language_instruction_images/success-00188/step0000_shoulder_image_1.jpeg
  ...
```

## 2b. Generate dense descriptions

Split a trajectory into fixed-duration clips (default **2s @ 15 fps → 30
frames**) and ask a VLM how the scene changes from each clip's first frame to
its last, conditioned on the episode language instruction:

```bash
uv run python -m pipeline.dense_description.generate \
  --config configs/dense_description/default.yaml

# or pass a tfrecord directly:
uv run python -m pipeline.dense_description.generate \
  datasets/droid/success/success-00285.tfrecord \
  --provider gemini --clip-seconds 2 --save-images --max-clips 3
```

Outputs go under `outputs/dense_descriptions/` (optional start/end frames under
`outputs/dense_description_images/<record>/`). Each clip block looks like:

```
[clip 0] steps 0-29
  language: Cover the green object with the blue towel
  description: The arm draws the blue towel across the counter toward the green object...
  (image) start/shoulder_image_1: ...
  (image) end/shoulder_image_1: ...
```

Visualize a run (start vs end frames + description per clip):

```bash
uv run python scripts/summarize_dense_descriptions.py \
  outputs/dense_descriptions/success-00285_gemini_20260821-134039.txt \
  --open
```

### Grading dense descriptions (correctness rubric)

Few-shot ablation and model-sweep runs (`scripts/batch_fewshot_ablations.py`,
`scripts/batch_model_effort_sweep.py`) grade every description against the
rubric in `pipeline/dense_description/rubric.py`. A description **passes only if
every criterion passes**: object naming, manipulated object, final gripper
state, final gripper position, final object positions/states, action fidelity,
per-view consistency, and completeness/specificity. A VLM judge (default
`gpt-6-luna`, `xhigh`) sees the start/end stills plus intermediate clip frames
and the task instruction; its verdict is stored as `"judge"` in each result JSON
and shown in the HTML reports. Re-grade an existing sweep with `--judge-only`;
skip grading with `--no-judge`.

To iterate on the prompt, score it on the scene-disjoint train/test clip sets
in `pipeline/dense_description/eval_sets/` (see its README):

```bash
uv run python scripts/eval_dense_prompt.py --split train --prompt-file my_prompt.txt --name v2
```

## Estimating cost

Pass `--estimate-cost` to record an approximate USD cost for the run (works with
or without `--judge`):

```bash
uv run python -m pipeline.language_instruction.generate \
  datasets/droid/success/success-00285.tfrecord \
  --provider gemini --judge --estimate-cost
```

The generator accumulates the input/output token counts reported by each API
call (image tokens are already included in the input counts) and multiplies them
by the per-model prices in `pipeline/language_instruction/pricing.py`. Both the
generation model and, when enabled, the judge model are counted. The headline
metric is **cost per step** — the total run cost divided by the number of
trajectory steps at which we asked for a new set of instructions:

```
cost per step = total cost / number of generation steps
```

These fields are written into the run `.txt` header:

```
generation_cost_usd: 0.004120
judge_cost_usd: 0.002980
estimated_cost_total_usd: 0.007100
estimated_cost_per_step_usd: 0.000394
```

Prices are approximate list prices and drift over time — edit `MODEL_PRICING`
in `pricing.py` (USD per 1M tokens, `(input, output)`) to keep them current. A
model with no pricing entry (or the offline `dummy`/local `hf` backends) reports
an "unknown" cost rather than a wrong one.

The two viewer scripts surface these numbers automatically:

- `summarize_language_instructions.py` renders an **Estimated cost** card.
- `compare_language_instructions.py` adds a **cost / step** column to the models
  table, making it easy to weigh quality against price when comparing models.

Runs generated without `--estimate-cost` simply omit the cost display.
## 3. Generate subgoal images (Stage B)

Stage B is the image analogue of Stage A: given a trajectory step and an
instruction, it produces a **subgoal image** — the scene a few moments into
executing the instruction (a scene-level change, with the robot's pose roughly
unchanged). It edits all three cameras, and can also use the real `t+k` future
frame as the subgoal. It runs on a small on-disk *example set* and is independent
of Stage A.

### 3a. Prepare an example set

Extract a handful of steps from one DROID RLDS episode (three cameras + the real
`t+k` future frames + instruction + proprioceptive state):

```bash
uv run python scripts/prepare_subgoal_examples.py \
  --dataset-dir datasets/droid/droid_100/1.0.0 \
  --episode-index 0 --num-examples 10 --interval 12 --start 20 --k 30
```

This writes `outputs/subgoal_examples/<episode-id>/` and prints the exact path.
Save it in a shell variable for the commands below:

```bash
EX=outputs/subgoal_examples/Mon_Apr_17_14:48:05_2023
```

### 3b. Generate subgoal images, then visualize

```bash
uv run python -m pipeline.subgoal_image.generate \
  --examples "$EX" \
  --backend gemini_image openai_image real_future \
  --prompt-template default \
  --limit 10 --ceiling 5.0 \
  --output outputs/subgoal_images/run1
```

```bash
uv run python scripts/summarize_subgoal_images.py outputs/subgoal_images/run1
```

The visualizer writes a self-contained HTML contact sheet to
`outputs/visualizations/subgoal_run1.html` — source vs subgoal for all three
cameras, the perceptual-hash delta, and the prompt-template id per variant.

### 3c. Experiment with prompts

Prompt templates live in **`pipeline/subgoal_image/prompts.py`** (the `TEMPLATES`
dict). Edit an existing template or add a new named one, then re-run. Pass
`--no-cache` so every run actually re-hits the API, and keep it cheap while
tuning (`--limit 2 --cameras exterior_1`, a low `--ceiling`):

```bash
# edit TEMPLATES in pipeline/subgoal_image/prompts.py, then:
uv run python -m pipeline.subgoal_image.generate \
  --examples "$EX" \
  --backend gemini_image openai_image \
  --prompt-template default \
  --limit 2 --cameras exterior_1 \
  --no-cache --ceiling 1.0 \
  --output outputs/subgoal_images/tune1
uv run python scripts/summarize_subgoal_images.py outputs/subgoal_images/tune1
```

Try wording without editing the file by passing a **literal** template (it must
contain `{instruction}`):

```bash
uv run python -m pipeline.subgoal_image.generate \
  --examples "$EX" --backend gemini_image \
  --prompt-template "Robot camera. Instruction: \"{instruction}\". Nudge the target object slightly toward its goal; same viewpoint; arm unchanged; not finished." \
  --limit 2 --cameras exterior_1 --no-cache --ceiling 1.0 \
  --output outputs/subgoal_images/tune2
uv run python scripts/summarize_subgoal_images.py outputs/subgoal_images/tune2
```

Compare several prompts side-by-side in one contact sheet (they stack under each
source frame):

```bash
uv run python -m pipeline.subgoal_image.generate \
  --examples "$EX" \
  --backend gemini_image openai_image \
  --prompt-template default minimal object_centric \
  --limit 2 --cameras exterior_1 --no-cache --ceiling 2.0 \
  --output outputs/subgoal_images/tune_compare
uv run python scripts/summarize_subgoal_images.py outputs/subgoal_images/tune_compare
```

### CLI options

| Flag | Default | Description |
| --- | --- | --- |
| `--examples` | (required) | Example-set dir (contains `meta.json`). |
| `--backend` | `real_future dummy_image` | One or more of `gemini_image`, `openai_image`, `real_future`, `dummy_image`. |
| `--prompt-template` | `default` | Template name(s) from `prompts.py`, or literal template string(s) containing `{instruction}`. |
| `--cameras` | all three | Which cameras to edit (`exterior_1`, `exterior_2`, `wrist`). |
| `--limit` | all | Only the first N examples. |
| `--instruction` | each example's own | Override the instruction for all examples. |
| `--ceiling` | `5.0` | Hard $ spend ceiling; aborts before overspending. |
| `--no-cache` | off | Never read/write the edit cache (always re-run edits). |
| `--no-spend` | off | Drop paid backends; run only `real_future` / `dummy_image`. |
| `--gemini-model` | `gemini-3.1-flash-image` | Gemini image-edit model. |
| `--openai-model` / `--openai-quality` | `gpt-image-2` / `low` | OpenAI model and quality (`low`/`medium`/`high`/`auto`). |

Measured on a 320x180 DROID frame (2026-08-20): `gpt-image-2` costs **$0.006 /
$0.037 / $0.141** per image at low / medium / high quality (19 / 38 / 100 s), and
`gemini-3.1-flash-image` **$0.083** (8 s). Quality is the dominant cost *and*
latency knob on OpenAI. Both models return images ~5x larger than the source
frame. `gemini-3-pro-image` and the older `gpt-image-1.5` / `gpt-image-1` /
`gpt-image-1-mini` remain selectable.
| `--output` | auto-named | Run output dir under `outputs/subgoal_images/`. |

The two most important knobs while tuning:

- **`--prompt-template`** — the wording that steers the edit (edit `prompts.py`
  or pass a literal).
- **`--backend`** — `gemini_image` tends to under-edit exterior views,
  `openai_image` edits more but reshapes the aspect ratio, `real_future` is the
  real future frame (a useful ground-truth reference for "how much should change").

## Choosing / adding a VLM backend

Backends live in `pipeline/language_instruction/vlm.py`. Each implements a single
method, `generate(prompt, images) -> str`, and registers itself under a provider
name. Built-in backends:

- `openai` — GPT models via the `openai` SDK
- `gemini` — Gemini models via `google-genai`
- `dummy` — offline stub that returns canned instructions

Add a new provider by subclassing `VLM` and decorating it:

```python
from pipeline.language_instruction.vlm import VLM, register_vlm

@register_vlm("myprovider")
class MyVLM(VLM):
    def __init__(self, model, **kwargs):
        super().__init__(model)
        # set up your client here

    def generate(self, prompt: str, images: list[bytes]) -> str:
        ...  # return the model's raw text response
```

It is then selectable via `--provider myprovider`.

## Programmatic use

```python
from pathlib import Path
from pipeline.language_instruction import GenerationConfig, generate_instructions

config = GenerationConfig(
    record_path=Path("datasets/droid/success/success-00188.tfrecord"),
    provider="gemini",
    step_interval=25,
    num_instructions=3,
    save_images=True,
)
result = generate_instructions(config)
for step in result.steps:
    print(step.step, step.instructions, step.image_paths)
```

`generate_instructions` returns structured `StepInstructions(step, instructions,
raw_response, image_paths)` objects rather than only writing text, which makes it
straightforward to feed the results into downstream tooling.

## Explorations

Prototype investigations that are intentionally kept out of the `pipeline/`
package (self-contained, may pull large external models/weights):

- **`explorations/image_edit/`** — the A/B/C evaluation harness for Stage B's own
  hosted editors (Gemini / OpenAI), on the same situations, conditions and units
  as the two world-model explorations below, so all three can be read against
  each other. Adds the two controls a single image needs: a **no-op floor** (what
  the model changes when told to change nothing) and a **resample null** (the same
  request asked twice). No venv, no weights — runs on the main venv. See its `README.md`.
- **`explorations/dreamzero/`** — evaluating [DreamZero-DROID](https://huggingface.co/GEAR-Dreams/DreamZero-DROID)
  (14B Wan-based World Action Model) as a single model that jointly generates a
  future **subgoal video + action chunk** — i.e. a possible combined replacement
  for the image and action stages. Includes a from-scratch reproduce guide (with
  the CUDA/flash-attn/deepspeed gotchas), a single-GPU serving script, and an
  A/B/C instruction-following experiment. See its `README.md`.

## Roadmap

- **Instruction verification**: prompt a VLM with each generated instruction and
  its corresponding step frames to judge whether the instruction is achievable
  and well-grounded. The structured `(step, instructions, image_paths)` output is
  designed to be consumed directly by this future verification pass.

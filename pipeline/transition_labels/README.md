# DROID: current scene and change

One label per transition, independent of the original DROID instruction. Each
query contains only four images: current shoulder, current wrist, future from
the **same** shoulder, future wrist. The model first describes the current scene
in each view, then the hand motion, object/scene change, terminal grasp and the
evidence from each view. A nearby object is not necessarily held; apparent motion
in the wrist view is not necessarily object motion. The model sees both endpoints
in one call; the current-only distinction is an instruction, not an attention mask.

## Data and sampling

- Input is **uncompressed, one-episode-per-Example partner TFRecords** (not RLDS).
  Use the regional copy that contains all three sources. Source comes from the
  shard, not the wording of the recorded episode path.
- DROID success/failure: discard **all** rows with squared norm of the first
  three components of commanded camera-independent Cartesian velocity
  (`action/cartesian_velocity`) **≤ 0.001**. Rotation, gripper changes and
  measured joint motion do not affect this filter. RoboArena: keep every row,
  regardless of what motion fields are present.
- Sample `start` uniformly among the retained indices with 30 subsequent
  retained steps. Use the exact `start + 30` endpoint on that compacted timeline.
  At nominal 15 Hz this is 2 seconds of retained data; the wall-clock gap may be
  longer. Never interpolate, substitute a closer frame, or independently sample
  another camera for the future. Short episodes and episodes without a
  wrist plus at least one length-aligned shoulder are ineligible.
- `balanced` allocates equal numbers of **examples per source** (within one).
  Within each source, visit eligible trajectories in seeded random order,
  at most once per pass, before taking a second distinct window from any of them.
  Use `trajectory` instead to give each trajectory in the combined dataset equal
  weight, or `window` for uniform sampling without replacement over all eligible
  windows. These are different distributions. No mode repeats a window in a plan.
- Draw one of the available shoulders uniformly per window (use the only
  available one if there is just one). Preserve native size; follow the parent
  image code for 180-degree wrist rotation and 1.5x contrast. Record native indices,
  removed rows, JPEG SHA-256s, camera ID, episode identity and shard revision locally.
- Two fixed, manually annotated worked examples use the same schema and views.
  Their trajectories are excluded from query sampling. No dataset instruction,
  action, proprio, success/failure indicator, trajectory filename or lab name
  enters the model prompt. The worked-example captions and the names of the four
  image slots are supplied. `request.py` is the common request builder.

## Region and environment

Use Python 3.11. Install `requirements.txt` for the labeling client. On the
CPU host that reads raw examples, also install `tensorflow-cpu>=2.16,<2.21`.
The extraction and API stages may run separately. Run modules from the repo root.
No GPU/TPU accelerator computation is required.

For the bulk job, use the CPU of an existing TPU worker **in the data bucket's
region** and its local disk or a same-region NFS. `gs://` opens verify GCE
metadata, the bucket's actual regional location, and the pinned object
generation. Unknown, different, dual or multi-region locations are refused.
Local paths must actually be local/same-region files, not aliases to a remote
mount. Do not use a GCS FUSE mount to bypass these checks.
Only selected endpoint JPEGs leave for OpenAI, not full trajectories.
Google-to-OpenAI uploads can still incur internet egress; local bucket reads
do not make those uploads free. No new VM, disk, or public media URL is required.

```bash
D=pipeline.transition_labels.data
B=pipeline.transition_labels.batch
work=outputs/transitions
python -m "$D" list-shards --bucket "$DROID_REGIONAL_BUCKET" --out "$work/shards.json"
python -m "$D" index --shards "$work/shards.json" --out "$work/index.jsonl" --workers 2
python -m "$D" support-plan --index "$work/index.jsonl" --out "$work/support-plan.jsonl"
python -m "$D" sample --index "$work/index.jsonl" --exclude "$work/support-plan.jsonl" \
  --count 600 --seed 42 --mix balanced --out "$work/query-plan.jsonl"
python -m "$D" extract --plan "$work/support-plan.jsonl" --out "$work/support"
python -m "$D" extract --plan "$work/query-plan.jsonl" --out "$work/query" --workers 4
```

`list-shards` defaults to `datasets/droid/{success,failure,roboarena}/`.
For an existing local mirror, supply a JSON list of `{"source": "...", "uri":
"/local/shard.tfrecord"}` to `index`. It caches per-shard eligibility, offsets
and revisions and validates TFRecord checksums when indexing and extracting.
Extraction groups requests by shard/episode so multiple anchors do not repeatedly
decode the entire episode. Limit worker count to the RAM available for full
serialized episodes. The separate `index --audit DIR` adapter takes a previously
audited campus cache; it does not read any origin GCS objects.

## Batch labeling

Set `OPENAI_API_KEY` privately on the *submitting* host. Do not add the key,
media, spools, receipts or labels to Git. Building a spool is offline:

```bash
python -m "$B" build --query "$work/query" --support "$work/support" \
  --out "$work/terra" --model gpt-6.1-terra --max-requests 600
```

For a large job, **optionally** call `stage-support --support "$work/support"
--out "$work/vision/files.json"` on the batch module **before** building, then
give `build --support-files "$work/vision/files.json"`. This uploads up to eight
fixed worked-example JPEGs to the OpenAI project once; subsequent requests
reference their file IDs instead of retransmitting those bytes. Query images are
always inline. Keep the uploaded files available in the same OpenAI project
until the last job finishes. This saves network/JSONL space, not model input
tokens. The four-example pilot used self-contained inline images.

Only the following explicit step submits paid batch requests; use an approved
request count and an appropriate project token quota:

```bash
python -m "$B" drive --spool "$work/terra" --max-requests 600 \
  --active-files 3 --parallel 2 --poll-seconds 120
```

- One model per spool, `/v1/responses`, 24-hour completion window. Default caps:
  80 MB or 1,000 records per file (whichever comes first); three in-flight files.
  The in-flight limit applies per spool, **not** per API account. Adjust for the
  project's actual queued-token limit. The SDK retries transient errors;
  `drive` backs off on rate limits. [OpenAI Batch limits](https://developers.openai.com/api/docs/guides/batch).
- Stop/restart the driver with the same spool. A lock prevents simultaneous
  coordinators. File hashes, sample-to-request mappings, job receipts and a
  pre-submission intent protect against accidental resubmission. On an ambiguous
  create, the driver searches for the original remote job. If it cannot
  determine what happened it stops rather than spend twice.
- `submit` fills free slots once; `collect` performs one read-only pass over
  existing jobs. Outputs join by `custom_id`, never by row order. Valid labels
  and failed, missing, refused or malformed rows are separate in
  `collected/<chunk hash>/{labels,errors}.jsonl`. Failures are **not** implicitly
  billed again. Re-plan only outstanding examples if retrying.

## Four-example comparison

The pilot took one window per episode from four distinct trajectories and labs
(two success, one failure, one RoboArena), balanced to within one with sampling
seed 29112027. The two worked examples are separate episodes. Each of
`gpt-6.2-astra`, `gpt-6.2-sol`, and `gpt-6.1-terra` received the same four
queries, strict output schema, 3,000 max output tokens, high image detail and low
reasoning. No second-stage judge call. To repeat with a fresh four-case package:

```bash
python -m pipeline.transition_labels.pilot --support "$work/support" \
  --query "$work/four" --out "$work/results" --confirm-requests 12
python -m pipeline.transition_labels.assessment "$work/results"
python -m pipeline.transition_labels.report --query "$work/four" --support "$work/support" \
  --results "$work/results" --scores "$work/blind_scores.json" --out "$work/report"
```

The assessment tool shows the named Astra reference and randomized challenger
labels A/B. Before revealing identities, the reviewer provides a JSON object
keyed by sample ID; each entry contains `title`, `image_check`, and `A` and `B`
objects, each with a five-element `scores` list and a `note`. Score current
scene, gripper motion, scene change, terminal contact and per-view grounding
from 0 to 2 each. The report contains the unedited texts, the actual JPEGs and
the single reviewer's judgments; it opens directly via `index.html` offline.

Run `python -m pytest tests/test_transition_labels.py` for offline tests.
On the CPU data host, `PYTHONPATH=. python tests/verify_transition_audit.py
PILOT_ROOT` independently re-frames the six real serialized episodes as
multi-record TFRecords and checks the endpoints and all 24 JPEG fingerprints
against the campus pilot. No OpenAI or GCS calls are needed for either check.

The hybrid campaign paces both uploads and **possible Batch execution**.
Previously accepted asynchronous files can start together much later: their
upload timestamps are not execution timestamps. Once any legacy backlog drains,
the dispatcher prefers Flex when it delivers at least 150 valid responses/min,
and then allows unused project headroom only when no Batch can still run.
Otherwise one 240-row file at most is eligible. It must be settled for at least
65 seconds before a replacement is submitted. An extra guard returns borrowed
Flex headroom before allowing that file; normal Flex is capped at 680/min with
Batch outstanding, versus a 920 joint ceiling under a 1,000/min provider
limit. Existing paid files are collected, not canceled. The final partial
Batch remains available to spend the remaining budget without overcommitting.

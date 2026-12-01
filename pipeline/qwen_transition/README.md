# DROID transition captions: Terra to Qwen3.6

Given two robot observations, describe the current shoulder and wrist views, then the change visible two seconds of retained motion later. No DROID language instruction, action, split indicator, episode ID or timestamp is fed to either model. The pipeline does not publicly release data, API outputs or checkpoints.

## Teacher corpus

* **One example:** four JPEGs: current shoulder, current wrist, future shoulder, future wrist. Pick one available shoulder uniformly and keep it for both endpoints. Use the two frozen teacher exemplars, view order, wrist rotation, contrast, and seven answer fields from the reviewed pilot. The source JPEGs are 512 by 288; the wrist is rotated 180 degrees.
* **Motion:** success and failure remove every row whose squared commanded Cartesian translation speed is at most 0.001. The endpoint is 30 retained steps after the anchor at nominal 15 Hz. Native elapsed time can be longer. RoboArena is not filtered. Both original frame indices and nominal seconds are recorded; the latter are not exposure timestamps.
* **Population:** all 620 files (389 success, 184 failure, 47 RoboArena) on the campus mirror matched generation-pinned cloud objects by CRC32C. Record framing is independently checked. Exclude both worked exemplars and all four pilot queries at trajectory level. The result is 71,971 success, 20,379 failure and 8,249 RoboArena eligible unique trajectories.
* **Sampling:** each complete 240-request file has 80 examples from each source. Visit each remaining trajectory in a shuffled pass before visiting one twice. Within each trajectory sample anchors uniformly without replacement. The smaller sources contribute more intervals per trajectory. The 2.1M-row candidate catalog is a reproducible draw order, not a claim that all are funded.
* **Holdout:** fixed hash rank per source. Hold out 720 success, 204 failure and 82 RoboArena trajectories. A physical trajectory never crosses folds; scenes or labs can occur in both.
* **Provenance:** sample ID, canonical trajectory, lab, shard URI/generation/CRC32C, original URI/generation, record index and byte offset, retained and native endpoints, shoulder, filtered-row count, each submitted JPEG's SHA-256, prompt digest, Batch/response IDs and returned usage.

### Budget and archives

Production uses the global Batch endpoint, `gpt-6.1-terra`, low effort, strict JSON, no tools, and at most 1,024 output tokens including reasoning. The same eight support photos are uploaded once. An exact server token count calibrates each new input geometry, with extra headroom. [Image token counting](https://developers.openai.com/api/docs/guides/token-counting) and [Batch pricing](https://developers.openai.com/api/docs/pricing).

The initial settled batches wrote the whole request to cache but reported no reads. The opt-in `prefix-cache-trial.json` selects one not-yet-submitted pack. Every tenth row marks the last fixed support image as an explicit cache boundary; the other rows are controls. No tokens or images change. An archived canary must have complete valid labels, equal mean input length, and at least 4% lower **input** cost on the treatment before subsequent packs use that setting. The same conservative reservation applies either way. [OpenAI cache breakpoints](https://developers.openai.com/api/docs/guides/prompt-caching).

If automatic cache reads later disappear, `flex/ENABLE_STATIC_RECHECK_V2` allows one fresh comparison on four ordinary Flex packs: 120 explicit hints and 120 automatic controls per pack. All 960 labels must validate. Metered input cost must fall at least 4% in each pack and 15% overall. A passing result keeps 5% automatic controls. Neither this comparison nor enabling the hint changes sampling or spends money on additional requests.

**Delivery speed.** Batch and explicitly requested Terra Flex have the same published token prices. Only the Bulk dispatcher assigns windows and reserves money. It may fund direct packs only while a Flex consumer is healthy; an atomic route entry prevents either path from sending the other's windows. Direct requests use the identical teacher prompt. The consumer first checks one real result, never falls back to Standard, and preserves a durable intent before each HTTP call. Ambiguous requests are never reissued. Direct reservations are twice the already-conservative Batch envelope; charge the actual Flex usage only when proven, and otherwise retain that upper bound. Retry documented unbilled resource-unavailable responses with backoff. A rolling-window gate shared by both paths leaves room below the observed 1,000/min limit; additional direct headroom comes from the project's reported request and token limits. [Flex terms and pricing](https://developers.openai.com/api/docs/guides/flex-processing).

`throughput --watch` records actual completed requests and separately counts labels available to train on. The accepted backlog can grow after 48 independently progressing Batch files and 6,000 clean responses. The ledger, observed provider queue capacity, rolling rate guard, and disk headroom still bound it. Only reproducible Batch JSONL may use the owner-only external scratch directory; the source map, request intents, financial journal, raw responses, and final labels remain in the durable locations below.

Terra returned an explicit 1,000 requests/minute limit on direct requests. It overrides the generic headers advertising 15,000 requests/minute, even though the [Batch documentation](https://developers.openai.com/api/docs/guides/batch#rate-limits) describes asynchronous and synchronous quotas separately. Both transports share a **920-row rolling-minute maximum**. Direct requests use at most 680/min while old Batch files drain; delayed files can execute together even if originally submitted slowly. After the last file settles and a full minute passes, a healthy exclusive Flex worker can use up to 880/min. Otherwise at most one new fallback Batch file can execute, with time to reclaim Flex headroom before submission. A project quota 429 cools both routes for at least one minute and then limits them jointly to 640/min for 15 minutes. Unbilled Flex-capacity refusals honor their own retry times; neither route switches to Standard.

One SQLite ledger reserves the worst-case input/cache and output cost **before** submitting. Integer nanodollars; $1,500 ceiling, $1 slack. Settle using per-response ordinary, cache-hit, write-TTL and output counts. Missing cost evidence stays at its upper bound. Immutable input digests, sample maps and a persisted create intent prevent a blind retry after an ambiguous timeout. There is no paid synchronous fallback. Place an empty `PAUSE_NEW` in the campaign root to stop new reservations and drain outstanding work.

To avoid opening a succession of new asynchronous jobs at the last few dollars, `flex/ALLOW_PARTIAL_FINAL_V1` lets a healthy Flex worker finish one affordable pack at a time. This applies **only** after other reservations settle and still reserves twice the exact upper bound for each row. If not even the next individual example fits, the dispatcher records the sample ID, input bound, and ledger remainder. The sealer checks this proof against the closed ledger. It never drops accepted jobs to make the dataset ready sooner.

In production, some individual Batch rows returned an explicit 1,000-RPM error. The scheduler now spaces 240-row submissions, reduces concurrency if acceptance drops, and continues collecting slow outstanding rows. A 429 does not become credit merely because it has no usage: `metering` also requires exact agreement between the Batch-level input/output token totals and every successful row. Credits are append-only and do not rewrite the original receipts.

| Artifact | Location |
|---|---|
| Read-only TFRecords | Markov `/raid/datasets/droid/{success,failure,roboarena}` |
| Ledger, sample plan, raw API replies, compact labels and provenance | Markov `/raid/users/pranav/droid_transition_terra_v1/` |
| Compact label/receipt backup | Lonesome `outputs/terra_campaign_v1/labels/` in this checkout |
| Private train/val Parquet containing four JPEGs and answer; source inventory | `gs://pranav-us-east5/droid_transition_terra_v1/{annotations,inventory}/` |
| Original Qwen, conversion and numerical reference | Kalman `/raid/users/pranav/droid_transition_terra_v1/` |

Cloud writes use a zero-generation precondition and verify size, CRC32C and SHA-256. Only regenerated scratch packs and this campaign's completed, backed-up input uploads are pruned. Each TPU host checks GCE metadata against bucket location and downloads immutable regional generations to worker-local scratch. No campus or cross-region reads in the train loop.

The dispatcher can keep two minutes of *runnable* direct requests ready. Groups in which all remaining requests are waiting on their individual retry timers do not count toward this target. Their full reservations stay in the same ledger until they settle. New groups are limited by the dollar cap, verified headroom, storage and a maximum of 128 open direct groups.

An optional second experiment holds the selected rate ceiling constant and alternates bursty and evenly paced dispatch over six four-minute windows. The paced version allows at most 0.45 seconds' worth of starts to accumulate. It is retained only if validated completions/minute improve by over 5% without an appreciable fall in acceptance. Neither variant bypasses the shared wire limiter, retries earlier, or changes a teacher request.

## Student

* **Parent:** [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/345d467b117d1fd5eda9b879a5988de9ae5f47a7), released BF16 tensors, not Qwen3.5 weights. The model uses the Qwen3.5-MoE architecture. [Pinned MaxText](https://github.com/AI-Hypercomputer/maxtext/tree/5c79cad4a21afd3e7fc6ef9688e6fc56ce317a9e). The 40-layer decoder repeats three GatedDeltaNet layers and one gated GQA layer. Width 2,048, 16 Q/2 KV heads in full attention, 256 routed experts, top 8 plus shared expert. A 27-layer width-1,152 ViT encodes images. Full SFT includes the vision tower and merger, router, experts, embeddings and output head. Additional speculative-decoding MTP tensors are not part of the standard next-token forward.
* **Images and text:** native rectangular geometry, 16-pixel patches, temporal size 2 (duplicate each still), 2-by-2 spatial merge. Each view gives 144 visual placeholders, 576 total, in a fixed 679-token student prefix. No exemplars. The empty thinking scaffold from the released non-thinking template is masked. Supervise only the final schema-checked JSON and assistant end token. Right-pad without truncating; round the longest actual sequence in the final manifest up to a multiple of 128.
* **Training:** token-weighted next-token cross entropy over answer+EOS. No router auxiliary loss or expert token dropping. AdamW, peak 1e-5, 3% linear warmup, cosine to 1e-6, beta1 0.9, beta2 0.95, epsilon 1e-8, decay 0.01, global gradient clip 1. BF16 compute with FP32 master weights and moments so small updates are retained.
* **Shuffle:** distribute a keyed permutation of source-balanced Parquet shards over 256 disjoint pools. Independently shuffle examples within each pool each epoch; one per pool per global batch. Mask the short tails at half-epoch boundaries. This is stratified shuffling, not an unrestricted permutation of every possible batch. Every real training sample occurs exactly once per epoch. Worker ownership follows addressable device indices; readers prefetch and parallelize decoding. Byte RGB goes to TPU, where normalization and patch rearrangement happen in the JIT.
* **Parallelism:** global batch 256, no gradient accumulation. Native TPU Flash/Splash attention, sparse expert grouped matmuls, scanned decoder. FSDP and expert parallelism stay within a slice, data parallelism spans slices. Start qualification with expert degree 8 and vocabulary tiles 2. The tiled 248,320-way head skips only aligned prefix positions with identically zero loss. The backbone still attends and backpropagates through the entire prompt and all four images.
* **Duration:** two epochs, full-state Orbax milestones at 0.5, 1, 1.5 and 2. Checkpoint directory indices equal optimizer update number minus one (upstream MaxText convention). Recovery seeks to the restored optimizer step in the exact deterministic data order. Validation is fixed. A qualification run is never a parent for production.

## Runbook

1. `campus_index`, `jpeg_index`, `corpus`, `verify_pack` build and independently verify source records and JPEGs. `campaign` reserves, submits and reconciles. `run_bulk` scales only after the 6k ramp passes. `backup_watch` and `archive` publish checksum-verified artifacts. Never start a second financial ledger.
2. `python -m pipeline.qwen_transition.dataset ROOT --tokenizer LOCAL_TOKENIZER` seals the final manifest. `--qualification` creates a separate snapshot which production rejects. Record the manifest digest, fold counts, longest sequence and half-epoch step count.
3. `reference` compares the input IDs, four image tensors, M-RoPE positions and masked targets with Transformers. It saves BF16 full-vocabulary logits at the start, interior and end of the answer. When the longest answer crosses a previously tested context boundary, use a real row in a manifest-pinned Parquet shard (`--archive-shard`, `--archive-sha256`, `--sample-id`) and add `--also-score` for the last and first positions on either side. Padding a shorter reference cannot test logits beyond its last real token. `train gold` compares after restore. `train qualify` takes real optimizer updates and checks Adam first moments in each major component. Enable XLA/TPU profiling for topology and throughput comparisons.
4. Use only a verified **BOUND TPU Master grant**. Check allocation IDs, then run `scripts/qwen_transition_worker.sh` on every worker. Stage the portable runtime, source, tokenizer, manifest, golden inputs and initial checkpoint in the same region. No non-TPU VMs or disks. Production refuses an unfrozen dataset, failed logit gate or an unmatched backward/placement qualification. Keep release pins, timing, actual hardware and restart instructions in the private handoff.
5. Run ten real optimizer updates on the exact final manifest before production. The backward receipt includes its byte SHA, global batch, topology, numerical settings and whether it was a preliminary snapshot. A receipt from a similarly shaped qualification corpus cannot authorize production.
6. `aot` cross-compiles the real multimodal train step for a specified v5p topology without a TPU allocation. `cpu_reference` separately compares the converted model with the actual HF model, and does not stand in for the required TPU check. `release` generates the worker env from SHA-verified release manifests. `seal_watch` waits for complete annotation and the immutable cloud archive. `metrics` relays only production scalars to the verified Berkeley W&B entity; no credentials or W&B calls in the TPU steps.

## Hardware qualification (not a production checkpoint)

The hardware timings below were measured at length 1,024 with the original
MaxText vision implementation. Later annotations exposed real inputs longer
than 1,024. Do not use those timings or receipts as a measurement at 1,152.
Our Qwen3.5 vision adapter changes only two operations to match the released
HF model: the final patch merger uses exact GELU (the 27 vision blocks still
use the tanh approximation), and the position interpolation result uses the
vision compute dtype rather than always rounding to BF16. No checkpoint
parameter name or shape changes. Production, backward qualification and AOT
use the same adapter. Numerical receipts name the vision profile; older
receipts cannot authorize training. CPU controls can vary the two operations
independently, and CPU and TPU now use the same pinned padding ID (248044).

On an independent real 1,033-token row padded to 1,152, the matched FP32
CPU comparison passed with maximum KL 0.000054 across five full-vocabulary
probes. BF16 CPU was less conclusive: the corrected model gave 0.01443
versus unpadded BF16 HF and 0.02848 versus padded BF16 HF (above the
0.025 gate), with all five top tokens matching both. Padded HF BF16 itself
differs from padded HF FP32 by 0.02973 at the most sensitive token. This
helps distinguish arithmetic sensitivity from a wrong token layout, but is
not a reason to loosen the TPU tolerance. The optional CPU-only
`merger-position-config-dtype` probe also forces the vision convolution,
norms and MLPs to the configured forward dtype; it is not the training default.

On a native 32-chip v5p in East5, the released PyTorch BF16 model and the
converted model agreed on the top token at all six checked answer positions
across two independent, four-image examples. We compared the entire vocabulary
at each position. The worst KL was 0.00947 with FP32 router projections versus
0.0534 on the first example with BF16 routing; both used TPU Flash attention.
Keep the router in FP32. Ordinary activations and expert matmuls remain BF16.

The two real-data checks each started fresh from the parent checkpoint. In
the unprofiled repeat, batch 256, length 1,024, expert parallelism 4, full
rematerialization and two vocabulary tiles took **5.09 s per update** (median
after warmup, synchronized across eight workers; measured range 5.04-5.12 s).
Compiled HBM footprint was 64.64 GiB per chip. All 35,107,181,936 standard
parameters restored as FP32 masters. Adam first moments were finite and
nonzero for every audited component. After ten updates, the separate 48-row
holdout scored 0.807 nats per answer/end token. This checks plumbing, not
caption quality or expected final validation performance.

On a native East5 v5p-256 (128 physical chips, 32 workers), the same model at
batch 256 and length 1,024 took **2.02 s/update** with EP8, minimal
rematerialization, two vocabulary tiles, FP32 routing and TPU Flash attention.
The later test loaded 160,771 real training rows and 1,640 held-out rows; the
ten updates started from the original weights, not a smoke checkpoint. After
warmup the synchronized times were 1.99-2.04 s. The held-out CE was 0.835
nats per answer/end token; all ten optimizer groups updated. At this length
two passes over one million **training** rows take 4.39 hours of optimizer
time on 128 chips, excluding input staging, compilation, checkpoint saves
and held-out scoring. The 32-chip estimate is 11.04 hours.

An all-identical broadcast minibatch on 128 chips exceeded the independently
chosen numerical tolerance (maximum HF-to-MaxText full-vocabulary KL 0.0526,
threshold 0.025). Neither reducing expert parallelism to four nor full
rematerialization fixed it. Highest dot precision reduced it to 0.0275, still
above threshold. This pathological batch is not the production input. A
second test put the same held-out row on two distant lanes of the real
sharded loader, surrounded by other trajectories. The worst KL was 0.02181
and 0.02076 for the two independent four-image references; all six top tokens
matched, and the two batch positions agreed. We retain the negative control;
these results do not establish invariance to every possible batch composition.
Two more lanes deliberately changed (a) the future answer after the first
scored position and (b) every masked padding token. On both references the
first change gave zero KL at the earlier prediction; the second gave zero KL
at all three predictions. Later logits for the changed answer are not compared
against the now-wrong HF target. These tests do not change the training data.
Placement-specific forward evidence is mandatory; a pass from a different
chip count, expert mesh, sequence length or numerical profile is not accepted.

For a different placement, compile with the measured manifest length and
repeat the real backward check. The 1,408-token native 128-chip case compiled
with minimal rematerialization and expert parallelism 8 at about 61.1 GiB per
chip; that is not a measured step time. The Flash block is the greatest common
divisor of the context length and 512 (at least 128) for both forward and
backward. Supply `--trace` to collect a separate profiler capture; its stop
boundary can take minutes and should never count as steady-state throughput.

Use `bash scripts/package_qwen_transition.sh <out-directory>` with the project
Python selected via `PYTHON` to build from committed source and smoke-test that
exact tarball. The process writing gate files is **JAX process zero**, not
necessarily TPU VM worker zero. A production grant, frozen final manifest,
and matching real-data qualification are all independently required.

`tests/verify_qwen_checkpoints.py` exercises the same MaxText/Orbax milestone
callback on CPU using a tiny NNX model and AdamW. It produces exactly four
full-state saves, reopens the checkpointer at the one-epoch boundary, restores
into a differently initialized model, and reaches bit-identical parameters,
optimizer moments and step counter versus uninterrupted training. The separate
`tests/verify_qwen_loader.py` checks the real four-view input order after seeking
to a restored update.

`tests/verify_qwen_multihost_resume.py` performs a finite East5 test on all
32 native workers. The 16x8 sharded AdamW fixture produced four full saves
and recovered every local parameter, moment and counter byte exactly at
updates 6 and 12. This tests the multi-host checkpoint implementation, not
the I/O duration of writing the full 35B-parameter training state.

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

One SQLite ledger reserves the worst-case input/cache and output cost **before** submitting. Integer nanodollars; $1,500 ceiling, $1 slack. Settle using per-response ordinary, cache-hit, write-TTL and output counts. Missing cost evidence stays at its upper bound. Immutable input digests, sample maps and a persisted create intent prevent a blind retry after an ambiguous timeout. There is no paid synchronous fallback. Place an empty `PAUSE_NEW` in the campaign root to stop new reservations and drain outstanding work.

| Artifact | Location |
|---|---|
| Read-only TFRecords | Markov `/raid/datasets/droid/{success,failure,roboarena}` |
| Ledger, sample plan, raw API replies, compact labels and provenance | Markov `/raid/users/pranav/droid_transition_terra_v1/` |
| Compact label/receipt backup | Lonesome `outputs/terra_campaign_v1/labels/` in this checkout |
| Private train/val Parquet containing four JPEGs and answer; source inventory | `gs://pranav-us-east5/droid_transition_terra_v1/{annotations,inventory}/` |
| Original Qwen, conversion and numerical reference | Kalman `/raid/users/pranav/droid_transition_terra_v1/` |

Cloud writes use a zero-generation precondition and verify size, CRC32C and SHA-256. Only regenerated scratch packs and this campaign's completed, backed-up input uploads are pruned. Each TPU host checks GCE metadata against bucket location and downloads immutable regional generations to worker-local scratch. No campus or cross-region reads in the train loop.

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
3. `reference` compares the input IDs, four image tensors, M-RoPE positions and masked targets with Transformers. It saves BF16 full-vocabulary logits at three answer positions. `train gold` compares against these after restore. `train qualify` takes real optimizer updates and checks Adam first moments in each major component. Enable XLA/TPU profiling for topology and throughput comparisons.
4. Use only a verified **BOUND TPU Master grant**. Check allocation IDs, then run `scripts/qwen_transition_worker.sh` on every worker. Stage the portable runtime, source, tokenizer, manifest, golden inputs and initial checkpoint in the same region. No non-TPU VMs or disks. Production refuses an unfrozen dataset, failed logit gate or an unmatched backward/placement qualification. Keep release pins, timing, actual hardware and restart instructions in the private handoff.

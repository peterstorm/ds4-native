# ds4-native

An inference engine that serves DeepSeek-V4.1-Flash (any release of it: 1017, 1214) at released precision on
two discrete GPUs, streaming routed experts from NVMe (one drive, or Store replicas on several) into a VRAM cache.
It reads DeepSeek's released Checkpoint itself; no conversion stands between them.

## Language

### Weights and storage

**Checkpoint**:
One DeepSeek-V4.1-Flash release as DeepSeek publishes it: a directory of `config.json`, `model.safetensors.index.json` and its safetensors shards, pinned by repository and revision (`deepseek-ai/DeepSeek-V4.1-Flash-1214@8108c1f`). The engine's source for everything: the Expert store is built from its Experts' released codes and scales (`ds4n-store-build`, repacked into GGML MXFP4 blocks by `core/checkpoint`, values and scales untouched), the Engram rows are its Engram tensors (`layers.{1,14}.engram.embed.weight` beside `.scale`), the end-of-sequence token is its config's. A Checkpoint with shards missing opens with what it has (`io::open_checkpoint`): serving needs only the Engram shards beside the config and index. Never qualified as "HF", "model files" or "weights dir".
_Avoid_: GGUF (the engine reads none), model (the architecture), checkpoint alone where a **KV checkpoint** could be meant

**Engram layout file**:
The Engram hashing constants of one Checkpoint — its token map onto the compressed vocabulary, pad id, the 48 bucket primes, the hash multipliers and each table's rows — as a small safetensors file (format `ds4n-engram-layout-1`, its `source` the Checkpoint's REPO@REVISION). Derived once from the Checkpoint's `config.json` and `tokenizer.json` by `tools/engram-layout` (pinned Python: the tokenizer's normalizers and NumPy's PCG64 stream are the derivation), read by `--engram-layout` and validated by `engram::parse_layout_file` through `make_layout`.
_Avoid_: Engram metadata (the GGUF's word for it), layout alone (the store and the copy have layouts too)

**Expert**:
One routed expert of one layer: its gate, up and down matrices (40 layers × 384 = 15,360 Experts).
_Avoid_: weight block, FFN

**Expert record**:
The on-disk bytes of one Expert, 18,800,640 B in released MXFP4 (codes plus E8M0 scales).
_Avoid_: blob, chunk

**Half**:
One GPU's share of an Expert under 2-way tensor parallelism (half the intermediate rows of gate/up, half the K of down).
_Avoid_: shard (reserved for files), slice

**Expert store**:
The file(s) holding every Expert record, read with direct I/O.
_Avoid_: model file, pack

**Store replica**:
A copy of the Expert store on a drive of its own (`--store A,B`, or `--store` repeated), checked against the first: same header, size and sampled pages (`io::open_replicas`). Reads spread over the replicas, each going to the one with fewest reads in flight (`replicas::next_replica`). On DS4.1 each replica holds at most `--replica-depth` reads, a batch going out as `replicas::Spread` decides (read by `io::ReplicaReader`), so the faster drive takes more; GLM-5.3 issues a layer's Halves at once, which alternates them.
_Avoid_: mirror (ZFS's word for its own redundancy), stripe (each replica holds every Expert record)

**Backbone**:
All non-routed weights (attention, shared expert, router, mHC, norms, embedding, head), always resident.
_Avoid_: dense model, base weights

**Engram row**:
One 264-byte FP8 n-gram embedding (256 values + 8 E8M0 scales) read from disk by hashed address; 48 per token.
_Avoid_: ngram cache entry

**Engram copy**:
The two Engram tables of a Checkpoint as 264-byte Engram rows on a drive of their own (a partition or a file), written by `ds4n-engram-copy --out` and read by `--engram PATH` with direct I/O (`engine::EngramRows::open_copy`). Each row is the Checkpoint's 256 weights of it then its 8 scales (`checkpoint::engram_rows`, which refuses a NaN). Layout (`core/engram_copy`): a 4 KiB header, then table 0 and table 1, each from a 4 KiB boundary, so a row is one aligned 4 or 8 KiB read. Checked on open against the Checkpoint it was copied from: the header's row counts and size, 64 sampled rows a table. The header is written last, after every row was compared, so a copy cut short is never accepted. The Checkpoint stays the source; without `--engram` the rows come from it, two reads a row.
_Avoid_: mirror (ZFS's word), cache (it holds every row, nothing is evicted), Engram store (the Expert store is another thing)

### Residency

**Slot**:
VRAM space for one Expert (one Half on each GPU).
_Avoid_: cache line, entry

**Expert cache**:
The set of Slots and the policy that decides which Experts occupy them.
_Avoid_: hotlist (that is antirez's preload table)

**Eviction policy**:
Which resident Expert a full layer's Slots give up for a Miss, never one the Route needs. GLM-5.3's are `Lru` and `CounterDecay` (`core/glm53/layer_expert_cache`, `--eviction lru|counter:N`): a counter adds one per Route naming the Expert, halves every count each N tokens, and evicts the lowest (count, last use, id). `counter:55` is the replay study's policy.
_Avoid_: replacement strategy, LFU (the halving makes it neither pure LFU nor LRU)

**RAM tier**:
Pinned host memory holding Expert records a Miss can come from over PCIe instead of the store (3,000 records, 56 GB). As a **victim tier** (`RamPolicy::Victim`) it holds what the Slots evicted -- each evicted Expert copied down from its Slot, a Load found there moving up and leaving it -- so the Slots and the tier hold distinct Experts, about one least-recently-used cache of both sizes. Inclusive (`popular`, `recent`), every decode Load's store read lands in it, so it holds Experts the Slots hold too.
_Avoid_: CPU lane (Maya computes on CPU; we do not)

**Hit**:
A routed Expert found in a Slot when a layer needs it.

**Miss**:
A routed Expert not in a Slot, served from the RAM tier or the Expert store.

**Exposed miss**:
The part of a Miss the GPU waits for; overlapped load time is not exposed.

**Near-miss**:
An Expert the router ranked just below a token's top 6 (ranks 7-16 by selection score). Never routed; the Expert cache counts it as a use, a hint of what the next tokens need.
_Avoid_: candidate (the indexer's candidate blocks), runner-up

**Access record**:
The sequence of every layer step's needed Experts and Near-misses as the Expert cache saw them, saved for replaying policies offline against Belady's optimal eviction (`core/cache_replay`).

**Ledger**:
Byte arithmetic that fixes Slot counts per GPU and phase from mandatory state, never from free-memory readings. GLM-5.3's is `core/glm53/ledger` (its **Claims**, then DS4.1's `ledger::plan_slots`).

**Runtime reserve**:
VRAM per GPU the Ledger leaves outside every claim: the CUDA context, kernel images, allocator rounding and headroom. A setting (`DecoderConfig::runtime_reserve_bytes`), never a reading; free memory after open shows what it really held. The GLM Ledger takes it from the card's *planned* size: CUDA's total (not nvidia-smi's, which counts the driver's reservation) rounded down to whole 256 MiB (`glm53::planned_card_bytes`), so the MiB a driver's reservation moves by never move a Slot.

### Execution

**Step**:
One forward pass producing one token for one Session.

**Round**:
One forward pass over up to 8 rows, layer by layer (a prefill chunk, DSpark verification rows, or one decode row); its outputs are exactly those of its rows decoded one at a time. Its rows are sorted by **Lane**, at consecutive positions within each (`model::round_index`): rows of one Session in the usual case, of several in a **Shared Round**.

**Lane**:
The GPUs' caches for one live Session -- its compressed rows, index keys, window rings, ratio-2 pools and DSpark feature rings -- and its Engram History; the engine has `--lanes N` of them (`lane::LaneCount`, a Lane named by a `lane::LaneId`), all the full context. A Lane is **busy** from the request that takes it until that request ends, and no other request is given it meanwhile. A live Session occupies one Lane; a prompt continuing a Lane's own conversation stays there, anything else takes a free Lane, else the least recently used one not busy (`core/rewind`).
_Avoid_: slot (VRAM for an Expert, and Maya's parked conversation), seat, stream (CUDA's)

**Shared Round**:
A Round holding rows of several Lanes, each row reading and writing only its own Lane's caches, so each layer's Experts stream once for all the Sessions in it; what a Round holds is `core/shared_round`'s to say. With one Lane (the default), or one request, Sessions **take turns** as before. Only a Lane writing alone drafts with DSpark: a Shared Round's rows are plain. `core/session_mix` and `ds4n-cache-study --sessions` replay recorded Sessions both ways (serving.md, Concurrent Sessions).
_Avoid_: batch (the prompt sweep's Cohort and Wave already batch rows of one Session), multi (Maya's protocol flag, not ours)

**Anchor**:
The last committed token, which the target has not decoded yet; a Draft starts from it, and a verify Round's first row is it.

**Draft**:
DSpark's five tokens after an Anchor, made in one pass by its three stages from the target's features at layers 37-39, each with a confidence (the probability the target accepts it given it accepts the ones before).
_Avoid_: speculation (the whole scheme), proposal

**Verify width**:
The rows a verify Round takes: the Anchor and that many minus one drafted tokens; 1 is a plain step. Chosen per Round from the confidences and the measured cost of rows (`core/speculation`).

**Base step**:
The time of a Step with zero Misses.

**Cohort**:
A group of prefill rows whose routed Experts are loaded once per layer and shared: a prompt sweep's chunk (up to 64K tokens; a longer prompt is read as several). GLM-5.3's is `DecoderConfig::cohort` (default 16K, a multiple of the Wave, `core/glm53/cohort`): every Cohort starts at a multiple of the Wave, so its Waves and Rounds are the whole prompt's and so are the bits, and a sweep's buffers are sized for one Cohort, not for the capacity.

**Prompt sweep**:
A Cohort's pass through the model layer by layer: every row through layer L before any goes on, so each layer's Experts are read once per Cohort (`Decoder::prefill`).

**Wave**:
Up to 64 Rounds of a prompt sweep whose attention halves run as one batch: every kernel over all the Wave's rows, each GEMV's weights read once per Wave. The window ring outlasts the window by a Wave, so the Wave writes its rows' KV before any of them attends.

**Decoder tail**:
The last `kDecoderTail` (3,053 = 640 + 19 × 127) rows of a prompt read, the only rows a grouped Prompt sweep runs the decoder layers (20–39) on, their windows cut at the tail's first row; below it, layer 20 only compresses its KV and index keys, which every decoder row reads (`model::decoder_tail`). The decoder half's own state is its window rings, and a row's output at layer 20 + j reaches back (j + 1) × 127 positions, so from the tail on the last Round and every ring position a later read can reach come out as a read through every layer leaves them (the 1017 report's CED: "nearly halves prefill computation"). `DS4N_DECODER_TAIL=0` turns it off.
_Avoid_: YOCO skip, replay trim (DeepSeek's lossy 128-row form)

**Grouped MoE**:
A prompt sweep's MoE per layer: each routed Expert run once over all the Cohort's tokens it serves, in groups of 8 token columns, accumulated in the Round's combine order (`core/moe_groups`). An Expert's consecutive groups (an **Expert run**) share one GEMV job, each weight read feeding all of them; the accumulation runs per token, its columns in group order. GLM-5.3's is `cuda/glm53/grouped_moe` (`GroupedMoe`): its groups come from `core/glm53/moe_plan` `group_tokens`, the shared Expert's after the routed ones, and it runs the Reference configuration or a `moe_roundings` Departure (the oracle tool's `--gpu`).

**Exchange**:
The two GPUs' sum of a tensor-parallel FP32 partial (attention output, MoE output, Engram KV): both end with bf16(GPU 0's + GPU 1's), the same bits whichever way it travels. The kernel exchange pushes over P2P and spins on the peer's flags (decode, Engram KV); a prompt sweep's attention and MoE exchanges go by the copy engines on a link stream beside compute (`SweepLink`).
_Avoid_: all-reduce (two GPUs and a fixed operand order, not a collective), sync

**Append**:
New prompt tokens added to an existing Session (a tool result, a user turn).

**Session**:
One conversation's KV state plus its token history.

**KV checkpoint**:
A Session set aside whole in host RAM — both GPUs' compressed and index rows below its position and its rings, and, when it ran past its last prompt's end, the rings at that end (its **turn**: its next turn re-renders the reply from early in it, beyond its own rings' reach, after the Rewind point there may be gone) — when another conversation takes the GPUs, and taken back (copied, so it can also lend just its prefix) when a prompt continues it (`Decoder::checkpoint`, `keep_turn`, `take_back`; `rewind::Checkpoint::turn`). Least recently used go first past the budget.
_Avoid_: slot (Maya's word for it, and ours for VRAM), parked session (prose only)

**Resume**:
Starting a prompt at a position instead of 0: the prompt's longest prefix shared with KV the engine holds (a Lane's -- its own in place, or another Lane's prefix copied over, a **borrow** -- or a KV checkpoint's), cut back to a position some ring state still answers Exactly (the window and feature rings at most 512 positions written past it, an odd position's ratio-2 pool at most 15; `core/rewind`). The compressed and index caches are written once per position — below a position, the same bits for every conversation with those tokens — so they never limit it.

**Split**:
Reading a prompt in two pieces with a Rewind point between, where it leaves tokens another kept state shares (a subagent leaving its parent's system prompt), so the next prompt sharing them Resumes there.

**Frontier**:
One past the highest position a Session's caches were written at, a verify Round's discarded rows included; how far it runs ahead of a position decides whether a Resume there is Exact.

**Rewind point**:
The window rings, ratio-2 pools and DSpark feature rings at one position, with the tokens they were written for, copied to pinned host memory (a prompt's end, or a Split): restored over any KV that holds those tokens, a prompt Resumes near that position — a chat's next turn (which drops the previous reply's reasoning and shares the previous prompt but its last token), a subagent under a system prompt another state shares. Not a KV checkpoint: it holds no compressed or index rows.
_Avoid_: snapshot (the code's WindowSnapshot is a Rewind point's buffer), slot (Maya's word, and ours for VRAM)

**Reply**:
The tokens one request writes after its prompt, under its rules (`core/reply`): it ends at an end-of-turn token ("stop"), at max_new or the context ("length"), or at a STOP ("cancel"); a reasoning block still open after the thinking budget is closed by forcing its end token.

**Draw index**:
The k-th pick of a Reply samples with draw k of its seed (`core/sampler`), so a verify Round, picking each row with its own index, writes the Reply plain steps would.

**Routing plan**:
One Step's routing: the distinct routed Experts in ascending id, the tokens each serves and their weights; its order is the combine order (`moe::Plan`).
_Avoid_: dispatch table, job list

**Cache-conditional routing**:
Adding a bonus λ to resident Experts' router selection scores before top-6 (the routing weights stay the unbiased scores): an approximation, opt-in (`ResidencyConfig::route_bonus`, `ds4n-model-run --ccr`), λ = 0 by default. Both GPUs route against the same residency table, since the host changes it for a step only after both routed it.
_Avoid_: CCR in prose (acronym fine in tables), routing bias (ambiguous with model's own bias terms)

### Correctness

**Reference configuration**:
A frozen build plus fixed kernel and reduction orders whose outputs define "exact" for this engine.

**Exact**:
Byte-identical full-vocabulary logits, token ids, KV bytes and counters versus the Reference configuration.

**Oracle**:
An independent slow implementation (antirez/ds4, Maya's `ref.py`, or the HF reference code) used to anchor the Reference configuration.

**Mix invariance**:
A request's prompt-end logits and Reply are bit-identical whether it ran alone or shared Rounds with any other requests, in any Lane: sharing changes timing, never output. The gate of Shared Rounds, as Slot-count invariance is the Expert cache's.

### GLM-5.3 (the second architecture)

The engine's second model, GLM-5.3 (`GlmMoeDsa`), has its own Backbone, Expert store layout (`core/glm53/store`) and executor, under `core/glm53/` and beside DS4.1's, never inside it. Terms above are DS4.1's unless a GLM entry here redefines them. Its pinned reference is transformers 5.16.0 (`ref/glm-5.3/README.md`).

**Selection**:
The key positions one query attends on one GLM layer: the indexer's best `index_topk` (2048) of the positions up to its own (all of them while there are fewer), ties going to the lower position.
_Avoid_: mask, topk indices (in prose), candidates (DS4.1's indexer's first level)

**Full layer** / **Shared layer**:
A Full layer runs its own indexer and makes the token's Selection. A Shared layer has no indexer and attends the Selection of the nearest Full layer below it for the same token. Layer 0 is always Full. The released schedule is `FFF`, then `SSSF` repeated (`indexer_types`, or `index_topk_freq` 4 / `index_skip_topk_offset` 3).

**Latent row**:
One position's MLA cache entry on one GLM layer: its KV latent (512 values, the `kv_a_layernorm` output) and its rotated shared RoPE key (64), plus its index key (128) on Full layers. Attention reads the latent through each head's slice of `kv_b_proj` (the absorbed form) and never expands it to per-head keys and values.
_Avoid_: compressed row (DS4.1's compressor), KV head

**Latent split**:
How the two GPUs share the Latent rows (`core/glm53/latent_split`): GPU 0 holds the even positions' rows and GPU 1 the odd ones', each at **index** position / 2 of its **half**, so each GPU's cache costs half the rows; the index keys stay on both, since each GPU's indexer scans every position. Attention reads the bytes the replicated cache held, in the same order, so the bits are unchanged: a **Round** **gathers** its selected rows from both halves (the peer's over P2P) into staging, and a **Prompt sweep** **stages** each layer's rows whole once per **Cohort**, its Waves reading them there (`RowSource`: `FromHalves`, `FromStaged`). A **KV checkpoint** holds both halves in the replicated layout.
_Avoid_: slot (a row's place in its half is its index; a **Slot** holds an **Expert**), shard (a GPU's share of an Expert is a **Half**), KV sharding

**Backbone part**:
The GLM-5.3 Backbone tensors of one kitaniai source shard, copied byte for byte into their own safetensors file (`backbone-NNNNN-of-00282.safetensors`, `core/glm53/backbone`). GLM's Backbone is exactly what its Expert store does not hold (`is_backbone`), which includes the MTP block's own Experts. One part per shard lets a shard leave the disk as soon as both of its halves are verified: its stored Expert tensors, each against its slice of its record, and its part.
_Avoid_: backbone shard (a shard is a source file), slice

**Semantics oracle**:
GLM-5.3's FP32 CPU oracle (`core/glm53/reference`). It agrees with the pinned reference to FP32 noise, checked by golden activations (`tests/data/glm53-golden.safetensors`), and runs the real weights a layer at a time (`ds4n-glm53-oracle-run`): a layer is begun (attention and routing, `begin_layer`), each Expert the Routes name is read once and run over every token it serves (`expert_outputs`), and the layer is finished with its Route's outputs (`finish_layer`), so no more than one layer's Backbone and the Experts in use are ever held. It is not a Reference configuration: the quantized GPU executor gets its own bit-exact oracle beside it, as DS4.1's did. The MoE's is `core/glm53/exact_moe` (`docs/design/glm53-reference-configuration.md`): the Expert codes themselves, never their FP32 values, on DS4.1's kernel arithmetic, with every rounding and summation order fixed; `ds4n-glm53-oracle-run --activations exact` runs it inside the Semantics oracle to measure what it loses. Everything else (attention, the indexer and its Selection, the Dense layers' MLP, the head) is `core/glm53/exact_attention`, the design's "attention side".

**Activation precision**:
The number format a GLM-5.3 Expert's linears read their inputs in (the feed-forward input, and silu(gate) × up before down_proj), for routed and shared Experts alike (`core/glm53/precision`): FP32 (the Semantics oracle), BF16 (W4A16), E4M3 (DS4.1's kernels) or MXFP4 (W4A4, as kitaniai's checkpoint declares it, with Quark's "even" scale). Attention, routers, indexers and the Dense layers' MLPs are not Experts and stay out of it. Choosing it is a Reference configuration decision, measured as KL against FP32 (`ds4n-glm53-oracle-run --activations`). The engine's is **E4M3** (plan, settled decision 8).
_Avoid_: "A4"/"A8" alone (say which format), activation dtype

**Claim**:
One kind of mandatory VRAM the GLM Ledger counts on each GPU (`glm53::Claim`): **Exchange**, **Backbone** (with the Slot tables, and the head on GPU 0), **Cache** (its half of the Latent rows under the **Latent split**, and every position's index key), **LayerScratch** (a Wave's attention and Dense MLP scratch, one Round's index scores, the split's gather staging and one staged layer), **Round** (a Round's activations, MoE buffers and logits) and **Sweep** (one Cohort's rows, routing and group lists, and the Expert scratch). Only Cache and LayerScratch grow with the capacity, the Sweep with the Cohort; the Slots are what the card holds past the Claims and the Runtime reserve. `Decoder::open` counts what it allocates by Claim and refuses to open when a count differs from the Ledger's.
_Avoid_: budget, usage (a Claim is planned bytes, not a reading)

**Route margin**:
How close one token's Expert choice on one Sparse GLM layer is to a tie: the worst chosen Expert's biased router score (sigmoid + `e_score_correction_bias`) minus the best unchosen one's (`Route::margin`). A route whose margin is within an engine's arithmetic noise can choose differently in that engine; on real weights the median is ~3.5e-3, about one BF16 step.
_Avoid_: router confidence, gap (unqualified)

**Deferral**:
Running a token's Misses one Sparse layer late, after KTransformers' Expert Deferral: on a Sparse layer that is not the last, each Route slot whose Expert was not resident when it routed, outside the token's `protect` heaviest slots, is **deferred** (`core/glm53/deferral`, `--defer N`; opt-in, lossy, Rounds of one token). The layer's output is its **immediate part** (the shared Expert and the slots not deferred); its **deferred part** (the deferred slots on that layer's own input, no shared Expert) is the **carry**, added in FP32 to the next Sparse layer's output before its residual: x = mid + (immediate + carry). The engine reads a deferred slot's Expert as a **late Load**, waited for only at the next Sparse layer, so a layer's compute no longer waits for every one of its Misses. Its cost is measured as KL by the oracle's `-dfN` streams, and `--check` replays it bit for bit.
_Avoid_: delayed experts, lazy loading (the Expert is still loaded on time for its own part)

**Load**:
A Miss being served in a Round (`Decoder::State::Load`): its Expert's evicted predecessor copied down into the RAM tier, then the Expert copied up into its Slot from the tier or, as its store reads land, from a staging record. On time, the layer waits for it; late (Deferral), the next Sparse layer does.

## Relationships

- An **Expert** has one **Expert record** in the **Expert store** and, under tensor parallelism, two **Halves**
- A **Slot** holds at most one **Expert**; the **Ledger** fixes how many **Slots** each GPU has
- On GLM-5.3 a GPU's VRAM is its **Claims**, its **Slots** and the **Runtime reserve**; a longer capacity takes **Slots**, a larger **Cohort** too, nothing else does
- A **Miss** is served from the **RAM tier** if present there, otherwise from the **Expert store**, from any of its **Store replicas**
- **Engram rows** come from the **Checkpoint** or, given one, its **Engram copy**: the same bytes, so the choice changes only which drive serves them
- An **Expert store**, an **Engram copy** and an **Engram layout file** each hold one **Checkpoint** (the store's header and the layout file name its revision); a model is served from one **Checkpoint**'s, never a mix
- A **Checkpoint** shard holding only built **Experts** may leave the disk once their layers are verified in the **Expert store** (`ds4n-store-build --verify`); the Engram shards stay, the **Engram copy**'s source
- A **Round** contains one to eight rows; a **Step** is a one-row **Round**; a **Round**'s **Routing plan** is the union of its rows' Experts, whatever their **Lanes**
- A live **Session** occupies one **Lane**; a **KV checkpoint** is a Session in no Lane
- A **KV checkpoint** holds one **Session** at one position; a later checkpoint of the same conversation replaces it
- A **Rewind point** belongs to no Session and no **Lane**: it serves any KV holding its tokens
- A **Resume** takes KV from a **Lane** (in place, or its prefix borrowed into another) or a **KV checkpoint**, and rings from that state, a **KV checkpoint**'s turn, or a **Rewind point** — whichever reads fewest of the prompt's tokens
- Every busy **Lane** has a row in every **Shared Round**; a **Prompt sweep** holds the GPUs alone, the other **Lanes** pausing
- **Cache-conditional routing** makes outputs depend on **Expert cache** contents; with λ = 0 every policy is **Exact**
- Under **Cache-conditional routing** the **Eviction policy** decides what is routed, so the engine, `--check`'s replay and the **Oracle** must run the same one, each **Round** advancing a counter's clock by its tokens
- **Deferral** is never **Exact** against λ's own stream: a deferred slot's contribution reaches the residual one Sparse layer late; `--check` holds the engine to the deferral replay, the **Oracle**'s KL holds the replay to the model
- On GLM-5.3 every **Shared layer** attends the **Selection** of the nearest **Full layer** below it; only **Full layers**' **Latent rows** carry index keys
- Under the **Latent split** each **Latent row** lives on exactly one GPU, but every **Selection** is made on both (each holds every index key), so each GPU knows which of its rows the other's attention needs; the split moves rows, never arithmetic, and a **Slot** count it frees changes outputs only through **Cache-conditional routing**
- A GLM-5.3 **Expert** (routed or shared) runs as two **Halves**, each GPU summing its routed **Halves** in **Routing plan** order and then its shared **Half**, and the **Exchange** gives the MoE output; the routing weight is folded in before down_proj, a different rounding from the pinned reference's order, never a different mathematics
- Every tensor of a GLM-5.3 source shard goes to exactly one of an **Expert record** and its shard's **Backbone part**; the shard may be deleted only when every one of them is verified there — per tensor (equal to its slice of its decoded **Expert record**), never per layer, since a shard may hold two layers' **Experts** and an **Expert** may span two shards

## Example Dialogue

> **Dev:** "If a **Round** has four DSpark rows, do we load each row's **Misses** separately?"
> **Domain expert:** "No — the **Round** loads the union of its rows' **Experts** once per layer. Each **Miss** is one **Expert record** read, split into two **Halves** that go to the two GPUs."
> **Dev:** "And with **Cache-conditional routing** off, can a different **Slot** count change the output?"
> **Domain expert:** "Never. At λ = 0 residency only changes timing; that is a gate in the **Reference configuration** suite."

## Flagged Ambiguities

- "cache" was used for the **Expert cache**, the RAM page cache, ZFS ARC and **KV checkpoints** — resolved: say **Expert cache**, page cache, ARC or **KV checkpoint**.
- "slot" in Project Maya also means a parked conversation — resolved: here **Slot** is VRAM for an **Expert**; parked conversations are **KV checkpoints**.
- "shard" means split files (a **Checkpoint**'s safetensors, GLM-5.3's source files) only — a GPU's share of an **Expert** is a **Half**.
- "checkpoint" meant both DeepSeek's release and a Session set aside in RAM — resolved: the release is the **Checkpoint**; the Session is always a **KV checkpoint** (and `--checkpoint-gb` its budget, `--checkpoint-dir` the Checkpoint).
- "live Session" meant the one conversation on the GPUs — resolved: with **Lanes** there is one per Lane; say "a Lane's Session", and "the live Session" only where one Lane is meant.
- "chunk" in the decoder (`Decoder::Gpu::Chunk`, `--sweep` chunks) is a **Cohort** — not an **Expert record** (which prose must not call a chunk); the code keeps the name for now.

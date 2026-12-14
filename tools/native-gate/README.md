# The native-checkpoint gate

ds4-native reads DeepSeek's released safetensors (the **Checkpoint**) directly. Until this change it
built the Expert store and read the Engram from antirez's merged MXFP4 GGUF of
DeepSeek-V4.1-Flash-1017. The engine was verified Exact against that path, so the gate needs no new
reference. Built from 1017's own Checkpoint, the native path must give the **same bytes** the GGUF
path gave: the same Engram layout, the same Expert records and the same Engram rows. If the bytes
are equal, every Exactness result measured through the GGUF carries over, and DeepSeek-V4.1-Flash-1214
(the same architecture, config and tokenizer, but new weights and no GGUF) can be served
through the native path.

The gate runs on a **sample** of 1017's Checkpoint, not all 510 GB of it (its Expert shards were
deleted after the GGUF-era build).

## Inputs

| What | Where (desktop) | Made by |
|---|---|---|
| The sample: config, index, tokenizer; whole shards 3, 22, 42 (the Experts of layers 0, 19, 39, sha256-checked); shards 47–48 as sparse files holding 8 windows of 65,536 rows of each Engram table | `/models/ds41/hf-1017-sample/` (`engram-windows.txt` lists the windows) | `fetch-1017-sample.sh OUT` (resumable; host tools only) |
| The Engram layout file derived from the sample's config and tokenizer | `/models/ds41/native-gate/engram-layout-1017.safetensors` | `tools/engram-layout/run.sh --checkpoint … --source deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1… --out …` |
| antirez's GGUF (reference for gate 1) | `/models/ds41/engram/DeepSeek-V4.1-Flash-1017-MXFP4.gguf` | — |
| The GGUF-built Expert store (reference for gate 2) | `/models/nvme2/ds41/experts.ds4n` | the pre-native `ds4n-store-build` |
| The GGUF-built Engram copy (reference for gate 3) | `/models/nvme2/ds41/engram.ds4n` | the pre-native `ds4n-engram-copy` |

## Gates

1. **Layout** (`tools/engram-layout/run.sh --gate --layout … --gguf … --checkpoint …`, which runs
   `compare_layout.py` in the pinned Python container). Every `deepseek41.engram.*` value of the
   GGUF must equal the layout file's: encoding, compressed vocabulary size, pad id, layer ids, row
   counts, token map, primes and multipliers. The GGUF's EOS id must also equal `config.json`'s.

   **1b.** The layout file parses in the engine to 1017's constants (the opt-in
   `DS4N_TEST_ENGRAM_LAYOUT` case of `ds4n_io_tests`).
2. **Expert store** (`ds4n-store-build --verify`). Every Expert of layers 0, 19 and 39 is rebuilt
   from its released I8 codes and E8M0 scales. Each record must equal the GGUF-built store's
   byte for byte: all 20 MiB-aligned bytes, padding included.
3. **Engram**. An Engram copy is written from the sample with `ds4n-engram-copy`; the sparse holes
   read as zero rows, which the copy takes like any other. Its header must equal the GGUF-built
   copy's, which means the same row counts and offsets. Every row of every window in
   `engram-windows.txt` must equal the GGUF-built copy's at the same offset (`cmp`).

Gates 1b to 3 run as one command in the dev image, from a build:

```sh
DS4N_SYNC_DIR='$HOME/dev/ds4-native-hf-sync' scripts/dev.sh bg gate -- \
  "tools/native-gate/run-gates.sh build /models/ds41/hf-1017-sample /models/nvme2/ds41/experts.ds4n \
   /models/nvme2/ds41/engram.ds4n /models/ds41/native-gate/engram-layout-1017.safetensors /models/ds41/native-gate"
```

## Results

| Gate | Result |
|---|---|
| 1 Layout | **IDENTICAL** (2026-12-14): encoding, `compressed_vocab_size` 99,092, `pad_id` 2, layer ids, rows, token map (129,280), primes (48), multipliers (8), and EOS 1. Layout derived with tokenizers 0.23.3, numpy 2.5.4 and sympy 1.14.0 (`/models/ds41/native-gate/gate1.log`). |
| 1b Layout in the engine | **PASS** (2026-12-14): the source, the token map's 129,280 ids, compressed vocabulary 99,092, pad id 2, and rows 384,006,168 and 384,016,682. |
| 2 Expert store | **IDENTICAL** (2026-12-14): all 1,152 Experts of layers 0, 19 and 39, every record byte for byte (6.9 s at 3.13 GB/s). |
| 3 Engram | **IDENTICAL** (2026-12-14): the copy header (row counts 384,006,168 and 384,016,682, table offsets 4,096 and 101,377,634,304), and all 16 windows (276,824,064 bytes of rows). Control, run by hand on the first gate copy: a row in a hole, zero in that copy, differs from the GGUF copy's, so `cmp` compares at those offsets. |

The whole run (gates 1b to 3, `run-gates.sh`) is logged in `/models/ds41/native-gate/gates.log`; gate 1 in `gate1.log` beside it.

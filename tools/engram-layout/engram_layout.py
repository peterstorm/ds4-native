#!/usr/bin/env python3
"""Derive DeepSeek-V4.1's Engram hashing layout from a released checkpoint.

    engram_layout.py --checkpoint DIR --source REPO@REVISION --out engram-layout.safetensors

The engine hashes each token's n-grams into the two Engram tables with constants the checkpoint
does not store: a compressed vocabulary (every token id mapped to one id per normalized spelling),
the prime bucket sizes and seeded odd multipliers. DeepSeek's reference inference/engram.py derives
them from config.json and the tokenizer; this is that derivation, as DwarfStar's
gguf-tools/deepseek41_metadata.py restates it (MIT). It runs once per checkpoint, with the
reference's own libraries (HF tokenizers' normalizers and NumPy's PCG64), so the engine reads the
arrays and carries no second implementation of Unicode normalization or NumPy's generator.

The output is a safetensors file (the engine parses it with core/safetensors):
  token_map    I32 [vocab_size]   vocab id -> compressed id
  layer_ids    I32 [2]            the Engram layers (1 and 14)
  primes       I32 [2, 24]        per layer, the 2-, 3- and 4-gram heads' bucket counts (8 each)
  multipliers  I64 [2, 4]         per layer, the hash multipliers (odd)
  rows         I64 [2]            per layer, the table's rows (the sum of its primes)
and metadata: format, encoding, compressed_vocab_size, pad_id, source (REPO@REVISION) and the
versions of the libraries that derived it.
"""

import argparse
import json
import os
import re
import struct
import sys

FORMAT = "ds4n-engram-layout-1"
ENCODING = "e4m3_e8m0_32_row264"


def compressed_token_map(tokenizer):
    from tokenizers import Regex, normalizers

    sentinel = ""
    normalizer = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(),
        normalizers.Lowercase(), normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel), normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    unique, result = {}, []
    for token_id in range(tokenizer.get_vocab_size(with_added_tokens=True)):
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        if "�" in text:
            key = tokenizer.id_to_token(token_id)
        else:
            key = normalizer.normalize_str(text) or text
        result.append(unique.setdefault(key, len(unique)))
    return result, len(unique)


def engram_layout(config, tokenizer):
    import numpy as np
    from sympy import nextprime

    token_map, vocab_size = compressed_token_map(tokenizer)
    if vocab_size != config["engram_compressed_vocab_size"]:
        raise ValueError(f"Engram vocabulary mismatch: {vocab_size}")
    if len(token_map) != config["vocab_size"]:
        raise ValueError("Engram requires every released tokenizer ID")
    layers = config["engram_layer_ids"]
    if len(layers) != 2 or config["engram_max_ngram_size"] != 4 or \
            config["engram_n_heads"] != 8 or config["engram_head_dim"] != 256:
        raise ValueError("unsupported Engram shape")
    seen, primes, multipliers = set(), [], []
    bound = (np.iinfo(np.int64).max // vocab_size) // 2
    for layer in layers:
        row = []
        for _ in range(config["engram_max_ngram_size"] - 1):
            current = config["engram_vocab_size"] - 1
            for _ in range(config["engram_n_heads"]):
                current = int(nextprime(current))
                while current in seen:
                    current = int(nextprime(current))
                seen.add(current)
                row.append(current)
        primes.append(row)
        rng = np.random.default_rng(10007 * layer)
        multipliers.append((rng.integers(0, bound, size=4, dtype=np.int64) * 2 + 1).tolist())
    if [sum(row) for row in primes] != config["engram_num_embeddings"]:
        raise ValueError("Engram table size differs from hash bucket layout")
    return dict(token_map=token_map, compressed_vocab_size=vocab_size,
                pad_id=token_map[config["engram_pad_token_id"]],
                rows=config["engram_num_embeddings"], layers=layers,
                primes=primes, multipliers=multipliers)


def safetensors_bytes(tensors, metadata):
    """tensors: name -> (dtype, shape, struct format char, flat values), in name order."""
    header, blobs, offset = {"__metadata__": metadata}, [], 0
    for name in sorted(tensors):
        dtype, shape, fmt, values = tensors[name]
        blob = struct.pack(f"<{len(values)}{fmt}", *values)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    text = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    text += b" " * (-len(text) % 8)  # the data section 8-byte aligned
    return struct.pack("<Q", len(text)) + text + b"".join(blobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source", required=True, help="REPO@REVISION the checkpoint was fetched from")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[^@\s]+/[^@\s]+@[0-9a-f]{40}", args.source):
        parser.error("--source is REPO@REVISION with a full commit hash")

    import numpy
    import sympy
    import tokenizers
    from tokenizers import Tokenizer

    with open(os.path.join(args.checkpoint, "config.json"), "rb") as fp:
        config = json.load(fp)
    if config.get("model_type") != "deepseek_v41":
        raise ValueError("not a DeepSeek V4.1 checkpoint")
    layout = engram_layout(config["text_config"], Tokenizer.from_file(os.path.join(args.checkpoint, "tokenizer.json")))

    tensors = {
        "token_map": ("I32", [len(layout["token_map"])], "i", layout["token_map"]),
        "layer_ids": ("I32", [2], "i", layout["layers"]),
        "primes": ("I32", [2, 24], "i", sum(layout["primes"], [])),
        "multipliers": ("I64", [2, 4], "q", sum(layout["multipliers"], [])),
        "rows": ("I64", [2], "q", layout["rows"]),
    }
    metadata = {
        "format": FORMAT,
        "encoding": ENCODING,
        "compressed_vocab_size": str(layout["compressed_vocab_size"]),
        "pad_id": str(layout["pad_id"]),
        "source": args.source,
        "derived_with": f"tokenizers {tokenizers.__version__}, numpy {numpy.__version__}, sympy {sympy.__version__}",
    }
    data = safetensors_bytes(tensors, metadata)
    tmp = args.out + ".tmp"
    with open(tmp, "wb") as fp:
        fp.write(data)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, args.out)
    print(f"wrote {args.out}: {len(layout['token_map'])} token ids -> {layout['compressed_vocab_size']} compressed, "
          f"rows {layout['rows']}, from {args.source}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"engram_layout: {error}")

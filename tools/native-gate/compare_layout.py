#!/usr/bin/env python3
"""Gate: an Engram layout file derived from a checkpoint against the GGUF the engine read until now.

    compare_layout.py --layout engram-layout.safetensors --gguf DeepSeek-V4.1-Flash-1017-MXFP4.gguf --checkpoint DIR

Every deepseek41.engram.* value of the GGUF (encoding, layer ids, rows, compressed vocabulary size,
pad id, token map, primes, multipliers) must equal the layout file's, and the GGUF's
tokenizer.ggml.eos_token_id the checkpoint's config.json eos_token_id. Exit 0 only when all do.
Only the GGUF's metadata is read (its first few hundred MB at most), never its tensors.
"""

import argparse
import json
import os
import struct
import sys

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9


class Reader:
    def __init__(self, fp):
        self.fp = fp

    def take(self, fmt):
        size = struct.calcsize("<" + fmt)
        data = self.fp.read(size)
        if len(data) != size:
            raise ValueError("GGUF metadata truncated")
        return struct.unpack("<" + fmt, data)

    def string(self):
        (n,) = self.take("Q")
        return self.fp.read(n).decode("utf-8")

    def value(self, kind):
        if kind == STRING:
            return self.string()
        if kind == ARRAY:
            element, count = self.take("IQ")
            if element == STRING:
                return [self.string() for _ in range(count)]
            if element not in SCALAR:
                raise ValueError(f"unsupported GGUF array type {element}")
            return list(self.take(f"{count}{SCALAR[element]}"))
        if kind not in SCALAR:
            raise ValueError(f"unsupported GGUF type {kind}")
        return self.take(SCALAR[kind])[0]


def gguf_metadata(path):
    with open(path, "rb") as fp:
        if fp.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF")
        r = Reader(fp)
        version, _, count = r.take("IQQ")
        if version != 3:
            raise ValueError(f"GGUF version {version}")
        kv = {}
        for _ in range(count):
            key = r.string()
            (kind,) = r.take("I")
            kv[key] = r.value(kind)
        return kv


def safetensors_file(path):
    with open(path, "rb") as fp:
        (n,) = struct.unpack("<Q", fp.read(8))
        header = json.loads(fp.read(n))
        data = fp.read()  # the data section: data_offsets count from here
    meta = header.pop("__metadata__", {})
    fmt = {"I32": "i", "I64": "q"}
    tensors = {}
    for name, t in header.items():
        begin, end = t["data_offsets"]
        count = (end - begin) // struct.calcsize(fmt[t["dtype"]])
        tensors[name] = list(struct.unpack(f"<{count}{fmt[t['dtype']]}", data[begin:end]))
    return meta, tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", required=True)
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    kv = gguf_metadata(args.gguf)
    meta, t = safetensors_file(args.layout)
    with open(os.path.join(args.checkpoint, "config.json"), "rb") as fp:
        config = json.load(fp)
    p = "deepseek41.engram."
    checks = [
        ("encoding", kv[p + "encoding"], meta["encoding"]),
        ("compressed_vocab_size", kv[p + "compressed_vocab_size"], int(meta["compressed_vocab_size"])),
        ("pad_id", kv[p + "pad_id"], int(meta["pad_id"])),
        ("layer_ids", kv[p + "layer_ids"], t["layer_ids"]),
        ("rows", kv[p + "rows"], t["rows"]),
        ("token_map", kv[p + "token_map"], t["token_map"]),
        ("primes", kv[p + "primes"], t["primes"]),
        ("multipliers", kv[p + "multipliers"], t["multipliers"]),
        ("eos_token_id (config.json)", kv["tokenizer.ggml.eos_token_id"], config["eos_token_id"]),
    ]
    failed = 0
    for name, want, got in checks:
        same = want == got
        failed += not same
        size = f" ({len(want)} values)" if isinstance(want, list) else f" = {want}"
        print(f"{'same' if same else 'DIFFERENT'}: {name}{size}")
    print(f"layout from {meta['source']} ({meta['derived_with']}) against the GGUF: "
          f"{'IDENTICAL' if not failed else f'{failed} DIFFER'}")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"compare_layout: {error}")

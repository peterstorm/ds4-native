#!/usr/bin/env bash
# The native-checkpoint gate, gates 2 and 3 (README.md): ds4-native built straight from DeepSeek's
# released DeepSeek-V4.1-Flash-1017 safetensors -- a sample of them, fetch-1017-sample.sh -- must give
# the bytes it built from antirez's GGUF. Run in the dev image (scripts/dev.sh run|bg), from a build:
#
#   tools/native-gate/run-gates.sh BUILD SAMPLE STORE COPY LAYOUT SCRATCH
#
#   BUILD    the build directory (ds4n-store-build, ds4n-engram-copy, ds4n_io_tests)
#   SAMPLE   the sample Checkpoint directory (.sample-complete, engram-windows.txt)
#   STORE    the Expert store built from the GGUF
#   COPY     the Engram copy written from the GGUF
#   LAYOUT   the Engram layout file tools/engram-layout derived from the sample's config and tokenizer
#   SCRATCH  a directory with room for an Engram copy (~203 GB, removed afterwards)
#
# 1b. layout: the layout file parses in the engine to 1017's constants (gate 1, the arrays against
#     the GGUF's, is tools/engram-layout/run.sh --gate).
# 2.  store: every Expert of the layers the sample holds (0, 19, 39), rebuilt from its released codes
#     and scales, equals its record in STORE (ds4n-store-build --verify).
# 3.  engram: an Engram copy written from the sample (its holes read as zero rows, which the copy
#     takes like any other) has COPY's header, and every row of every window in engram-windows.txt
#     equals COPY's at the same offset.
set -euo pipefail

BUILD="${1:?usage: run-gates.sh BUILD SAMPLE STORE COPY LAYOUT SCRATCH}"
SAMPLE="${2:?}" STORE="${3:?}" COPY="${4:?}" LAYOUT="${5:?}" SCRATCH="${6:?}"
ROW=264
ALIGN=4096

[ -f "$SAMPLE/.sample-complete" ] || { echo "error: $SAMPLE is not a complete sample (fetch-1017-sample.sh)" >&2; exit 1; }

echo "== gate 1b: the Engram layout file in the engine"
DS4N_TEST_ENGRAM_LAYOUT="$LAYOUT" "$BUILD/ds4n_io_tests" -tc='*1017 Engram layout file*' -s 2>&1 | tail -3

echo "== gate 2: Expert records from the released safetensors against $STORE"
"$BUILD/ds4n-store-build" --out "$STORE" --verify --layers 0-39 --threads 16 "$SAMPLE" 2>&1 | grep -v 'skipped$'

echo "== gate 3: an Engram copy from the released safetensors against $COPY"
gate_copy="$SCRATCH/engram-gate.ds4n"
trap 'rm -f "$gate_copy"' EXIT
"$BUILD/ds4n-engram-copy" --out "$gate_copy" "$SAMPLE" 2> >(tr '\r' '\n' | grep -v '^\(writing\|checking\) ' >&2)
cmp -n "$ALIGN" "$gate_copy" "$COPY" || { echo "error: the headers differ" >&2; exit 1; }
echo "header: identical"
# Each table's offset, from the header (core/engram_copy: the magic, four u32, rows[2], offset[2], bytes),
# which the header comparison above showed the two copies share.
read -r -a offsets < <(od -An -tu8 -j 40 -N 16 "$COPY")
windows=0 bytes=0
while read -r table first rows; do
  at=$((offsets[table] + first * ROW))
  cmp -i "$at:$at" -n $((rows * ROW)) "$gate_copy" "$COPY" || { echo "error: table $table rows $first + $rows differ" >&2; exit 1; }
  windows=$((windows + 1)) bytes=$((bytes + rows * ROW))
done <"$SAMPLE/engram-windows.txt"
echo "windows: $windows identical ($bytes bytes of rows)"
echo "== all gates passed"

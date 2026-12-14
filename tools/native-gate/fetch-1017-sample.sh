#!/usr/bin/env bash
# Fetch the sample of DeepSeek-V4.1-Flash-1017's released checkpoint that the native-checkpoint gate
# reads (tools/native-gate/README.md): what the GGUF-built Expert store and Engram copy are compared
# against, byte for byte, when rebuilt straight from DeepSeek's safetensors.
#
#   fetch-1017-sample.sh OUT
#
# Into OUT (resumable; re-run to continue), in this order:
#   - config.json, model.safetensors.index.json, tokenizer.json, tokenizer_config.json;
#   - shards 47 and 48 (the Engram tables of layers 1 and 14, ~101 GB each) as sparse files of their
#     full size: the header, then WINDOWS windows of WINDOW_ROWS rows of embed.weight and embed.scale,
#     each where it lies in the shard, the first at row 0 and the last ending at the last row; every
#     other byte is a hole. engram-windows.txt lists them ("table first_row rows"), the rows the gate
#     compares; it is written last, so its presence says the windows are all there;
#   - whole shards 3, 22 and 42: the routed Experts of layers 0, 19 and 39 (each layer's Experts lie
#     in one shard, layer L in shard L + 3), fetched as SEGMENT-byte ranges, JOBS at once, and
#     sha256-checked against the revision's LFS ids. Each landed segment leaves a marker, so a re-run
#     fetches only what is missing.
# Every range lands in a file of its own and is placed only when it has its full length: curl's retries
# can restart a range, which a pipe would append to what it already wrote.
# Only curl, jq, dd, truncate and xargs, so it runs on the host.
set -euo pipefail

OUT="${1:?usage: fetch-1017-sample.sh OUT}"
REPO="deepseek-ai/DeepSeek-V4.1-Flash-1017"
REV="1bae0e1088993b9b82de08f59de5be5a34e42170"
BASE="https://huggingface.co/$REPO/resolve/$REV"
EXPERT_SHARDS=(3 22 42)
ENGRAM_SHARDS=(47 48)   # table 0 (layer 1), table 1 (layer 14)
ENGRAM_LAYERS=(1 14)
WINDOWS="${WINDOWS:-8}"
WINDOW_ROWS="${WINDOW_ROWS:-65536}"
SEGMENT="${SEGMENT:-$((256 << 20))}"
JOBS="${JOBS:-8}"

die() { echo "error: $*" >&2; exit 1; }
shard() { printf 'model-%05d-of-00048.safetensors' "$1"; }
fetch() { curl -fsSL --retry 8 --retry-delay 15 --retry-all-errors "$@"; }

# put REMOTE LOCAL OFFSET BYTES: bytes [OFFSET, OFFSET + BYTES) of the remote file, placed there in the local one.
put() {
  local f=$1 local_file=$2 at=$3 n=$4 tmp
  tmp="$(mktemp -p "$OUT" ".range.XXXXXX")"
  for attempt in 1 2 3 4 5; do
    if fetch -r "$at-$((at + n - 1))" "$BASE/$f" -o "$tmp" && [ "$(stat -c %s "$tmp")" = "$n" ]; then
      dd if="$tmp" of="$OUT/$local_file" bs=4M oflag=seek_bytes seek="$at" conv=notrunc status=none
      rm -f "$tmp"
      return 0
    fi
    echo "range $at+$n of $f: attempt $attempt failed" >&2
    sleep 30
  done
  rm -f "$tmp"
  return 1
}
# segment FILE SIZE K: segment K of the remote FILE (SIZE bytes) into FILE.part, once.
segment() {
  local f=$1 size=$2 k=$3 at end
  [ -f "$OUT/.$f.segments/$k" ] && return 0
  at=$((k * SEGMENT))
  end=$((at + SEGMENT < size ? at + SEGMENT : size))
  put "$f" "$f.part" "$at" $((end - at)) || return 1
  : >"$OUT/.$f.segments/$k"
}
export -f put segment fetch
export OUT BASE SEGMENT

mkdir -p "$OUT"
api="$(fetch "https://huggingface.co/api/models/$REPO/revision/$REV?blobs=true")"
[ "$(jq -r .sha <<<"$api")" = "$REV" ] || die "the API did not answer for revision $REV"
lfs() { jq -r --arg f "$1" '.siblings[] | select(.rfilename == $f) | "\(.lfs.sha256) \(.size)"' <<<"$api"; }

for f in config.json model.safetensors.index.json tokenizer.json tokenizer_config.json; do
  [ -s "$OUT/$f" ] || { fetch "$BASE/$f" -o "$OUT/$f.part" && mv "$OUT/$f.part" "$OUT/$f"; }
done

if [ ! -f "$OUT/engram-windows.txt" ]; then
  windows="$OUT/engram-windows.txt.part"
  : >"$windows"
  for i in 0 1; do
    f="$(shard "${ENGRAM_SHARDS[$i]}")"
    read -r _ size < <(lfs "$f")
    n="$(fetch -r 0-7 "$BASE/$f" | od -An -tu8 | tr -d ' ')"
    header="$(fetch -r "8-$((n + 7))" "$BASE/$f")"
    if [ ! -f "$OUT/$f" ] || [ "$(stat -c %s "$OUT/$f")" != "$size" ]; then
      : >"$OUT/$f"
      put "$f" "$f" 0 $((n + 8)) || die "$f: header"
      truncate -s "$size" "$OUT/$f"
    fi
    e="layers.${ENGRAM_LAYERS[$i]}.engram.embed"
    read -r w0 w1 rows < <(jq -r --arg t "$e.weight" '.[$t] | "\(.data_offsets[0]) \(.data_offsets[1]) \(.shape[0])"' <<<"$header")
    read -r s0 s1 < <(jq -r --arg t "$e.scale" '.[$t] | "\(.data_offsets[0]) \(.data_offsets[1])"' <<<"$header")
    [ $((w1 - w0)) = $((rows * 256)) ] && [ $((s1 - s0)) = $((rows * 8)) ] || die "$f: $e is not $rows rows of 256 + 8 bytes"
    data=$((n + 8))
    for ((k = 0; k < WINDOWS; k++)); do
      first=$(((rows - WINDOW_ROWS) * k / (WINDOWS - 1)))
      echo "fetching $f table $i rows $first + $WINDOW_ROWS"
      put "$f" "$f" $((data + w0 + first * 256)) $((WINDOW_ROWS * 256)) || die "$f: window $k weights"
      put "$f" "$f" $((data + s0 + first * 8)) $((WINDOW_ROWS * 8)) || die "$f: window $k scales"
      echo "$i $first $WINDOW_ROWS" >>"$windows"
    done
  done
  mv "$windows" "$OUT/engram-windows.txt"
fi

for n in "${EXPERT_SHARDS[@]}"; do
  f="$(shard "$n")"
  read -r sha size < <(lfs "$f")
  if [ -f "$OUT/$f" ] && [ "$(stat -c %s "$OUT/$f")" = "$size" ]; then continue; fi
  segments="$OUT/.$f.segments"
  count=$(((size + SEGMENT - 1) / SEGMENT))
  if [ ! -d "$segments" ]; then
    mkdir -p "$segments"
    # A prefix a whole-file download left: its whole segments are there already.
    have=0
    [ -f "$OUT/$f.part" ] && have="$(stat -c %s "$OUT/$f.part")"
    for ((k = 0; (k + 1) * SEGMENT <= have; k++)); do : >"$segments/$k"; done
    [ -f "$OUT/$f.part" ] || : >"$OUT/$f.part"
    truncate -s "$size" "$OUT/$f.part"
  fi
  echo "fetching $f ($((size >> 30)) GiB, $(find "$segments" -type f | wc -l) of $count segments there)"
  seq 0 $((count - 1)) | xargs -P "$JOBS" -I{} bash -c 'segment "$@"' _ "$f" "$size" {} || die "$f: segments failed; re-run to continue"
  [ "$(find "$segments" -type f | wc -l)" = "$count" ] || die "$f: segments missing"
  [ "$(sha256sum "$OUT/$f.part" | cut -d' ' -f1)" = "$sha" ] || die "$f: sha256 differs from the revision's"
  mv "$OUT/$f.part" "$OUT/$f"
  rm -rf "$segments"
  echo "$f: complete, sha256 checked"
done

echo "$REPO@$REV" >"$OUT/.sample-complete"
echo "sample of $REPO@$REV complete in $OUT"

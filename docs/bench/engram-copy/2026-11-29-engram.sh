#!/usr/bin/env bash
# The Engram copy on the second NVMe (M.2_4, /models/nvme2, XFS), 2026-11-29: the gates serving.md
# (Engram copy) left pending, and the speed the copy buys, on ds4-native $C built in $B.
#
# The DS4.1 primary (ds41-1017-native) is stopped for the GPU window, once it reports no request
# in flight, and started again however this ends. Run it on the desktop, from the clone:
#   git -C ~/dev/ds4-native fetch -q origin && git -C ~/dev/ds4-native show origin/ds41/engram-source:docs/bench/engram-copy/2026-11-29-engram.sh >/tmp/engram.sh
#   nohup bash /tmp/engram.sh >/dev/null 2>&1 &      # progress: $OUT/status
#
#   build  a clean archive of C: ds4n_tests and ds4n_io_tests on the host, then the tools below.
#   copy   ds4n-engram-copy --out COPY (compares every row, writes the header last), then --check.
#          A file on the drive's one XFS partition, beside the Store replica: the engine reads it
#          with O_DIRECT, so the page cache plays no part, as on a raw partition.
#   exact  ds4n-layer-check over layers 0-15 (both Engram layers, 1 and 14) with the copy's rows
#          against the oracle; ds4n-serve-check --engram COPY --expect, every resume scenario.
#   speed  ds4n-model-run, prefill-bound (no DSpark, 32 steps, the long-prompt 8,800 Slots / 3,300
#          records), Store replicas on as served, GGUF rows (g) against copy rows (e), ABBA:
#            r60k  random tokens, 2.87M distinct rows: never cached (its 16 KB records are ~46 GB
#                  against the 4 GiB ARC), the fresh prompt the copy is for;
#            p60k  real text (serve-check's long prompt): ~49 % repeated rows.
#          Every logits/logprobs file must be byte-identical across a prompt's four runs (the copy
#          changes where rows come from, never which). DS4N_SWEEP_PROFILE=1 gives each phase's wait.
set -uo pipefail
C=0023a8fa2a29274e0f04468a2e1164666da6b8ad
SRC=$HOME/dev/ds4-native
B=/models/nvme2/build/ds4n-${C:0:7}
OUT=/models/nvme2/bench/2026-11-29-engram
COPY=/models/nvme2/ds41/engram.ds4n
IMAGE=ds4-native-dev:2
PRIMARY=ds41-1017-native
N=/models/ds41/native
GGUF=/models/ds41/engram/DeepSeek-V4.1-Flash-1017-MXFP4.gguf
STORES=$N/experts.ds4n,/models/nvme2/ds41/experts.ds4n
mkdir -p "$OUT"
log() { echo "$(date -Is) $*" | tee -a "$OUT/status"; }
die() { log "ABORT: $*"; exit 1; }

# --- build: a clean archive, the host tests ---------------------------------------------------------
git -C "$SRC" fetch -q origin
git -C "$SRC" cat-file -e "$C^{commit}" 2>/dev/null || die "$SRC has no commit $C"
if [ ! -x "$B/build/ds4n-engram-copy" ]; then
  rm -rf "$B" && mkdir -p "$B"
  git -C "$SRC" archive "$C" | tar -x -C "$B"
  log "building $C"
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$B:/src" -w /src "$IMAGE" bash -c \
    "cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc >/dev/null \
     && cmake --build build --target ds4n_tests ds4n_io_tests ds4n-engram-copy ds4n-model-run ds4n-serve-check ds4n-layer-check" \
    >"$OUT/build.out" 2>&1 || die "build failed: $OUT/build.out"
fi
log "built"
base=(--user "$(id -u):$(id -g)" -e HOME=/tmp -v "$B:/src:ro" -w /src -v "$OUT:/out" --security-opt seccomp=unconfined)
docker run --rm "${base[@]}" -v /models/ds41:/models/ds41:ro -v /models/nvme2:/models/nvme2:ro "$IMAGE" \
  bash -c "build/ds4n_tests && build/ds4n_io_tests" >"$OUT/tests.out" 2>&1 || die "host tests failed: $OUT/tests.out"
log "host tests pass"

# --- the window: the primary idle, then stopped --------------------------------------------------------
# Idle as the switcher's gate means it: zero requests in flight three times, 2 s apart.
idle=0
until ((idle == 3)); do
  running=$(curl -fsS -m 3 http://127.0.0.1:8010/metrics 2>/dev/null | awk '/^ds4:requests_running/ {print $2; exit}')
  if [ "${running:-}" = 0 ]; then idle=$((idle + 1)); else idle=0; fi
  sleep 2
done
log "stopping $PRIMARY (idle)"
docker stop "$PRIMARY" >/dev/null
trap 'log "starting $PRIMARY again"; docker start "$PRIMARY" >/dev/null; log "window over"' EXIT
gpus_free() { until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s += $1} END {print s}')" -lt 4000 ]; do sleep 10; done; }

# --- copy: written once, then checked -------------------------------------------------------------------
copy_check() {
  docker run --rm "${base[@]}" -v /models/ds41:/models/ds41:ro -v /models/nvme2:/models/nvme2:ro "$IMAGE" \
    build/ds4n-engram-copy --check "$COPY" "$GGUF"
}
# A copy already there that checks is kept (a rerun after a later step failed); anything else is rewritten.
if ! copy_check >/dev/null 2>&1; then
  # A half-written copy from an earlier run is overwritten, so its space counts as free.
  stale_gib=$(($([ -f "$COPY" ] && stat -c %s "$COPY" || echo 0) >> 30))
  free_gib=$(($(df --output=avail -B1G /models/nvme2 | tail -1 | tr -d ' G') + stale_gib))
  ((free_gib >= 200)) || die "/models/nvme2 has $free_gib GiB free for the copy; it takes ~190"
  log "writing $COPY"
  t0=$SECONDS
  docker run --rm "${base[@]}" -v /models/ds41:/models/ds41:ro -v /models/nvme2:/models/nvme2 "$IMAGE" \
    build/ds4n-engram-copy --out "$COPY" "$GGUF" >"$OUT/copy.out" 2>&1 || die "the copy failed: $OUT/copy.out"
  log "wrote $COPY in $((SECONDS - t0)) s"
fi
copy_check >"$OUT/check.out" 2>&1 || die "the copy does not check: $OUT/check.out"
log "copy checks: $(stat -c %s "$COPY") B"

run() { # NAME CMD: one GPU run, both GPUs to itself
  local name=$1; shift
  gpus_free; log "start $name"
  docker run --rm --name "engram-$name" --gpus all --ipc host --ulimit memlock=-1 "${base[@]}" -e DS4N_SWEEP_PROFILE=1 \
    -v /models/ds41:/models/ds41:ro -v /models/nvme2:/models/nvme2:ro "$IMAGE" bash -c "$*" >"$OUT/$name.out" 2>"$OUT/$name.err"
  log "end $name exit $?"
}

# --- exact ------------------------------------------------------------------------------------------------
run layer-check "build/ds4n-layer-check --backbone $N/backbone.safetensors --store $STORES --layers 16 \
  --gguf-meta $GGUF --engram-shards $GGUF --engram $COPY"
SC=$N/serve-check
run serve-check "build/ds4n-serve-check --backbone $N/backbone.safetensors --store $STORES --gguf $GGUF --engram $COPY \
  --tokens $SC/prompts/prose.tokens --system $SC/long/p60k.tokens --dspark /models/ds41/hf-1017-mtp --expect $SC/prose.logprobs.json \
  --slots 8400 --ram-records 3000 --prior /models/ds41/baseline/maya-expert-profile.bin --ram-policy victim"

# --- speed: GGUF rows (g) against the copy's (e), ABBA --------------------------------------------------
M="build/ds4n-model-run --backbone $N/backbone.safetensors --store $STORES --gguf $GGUF --slots 8800 --ram-records 3300 \
  --prior /models/ds41/baseline/maya-expert-profile.bin --ram-policy victim --steps 32"
prompt_dir() { case $1 in r60k) echo "$N/study/random" ;; p60k) echo "$SC/long" ;; esac; }
for p in r60k p60k; do
  for arm in g1 e1 e2 g2; do
    engram=""; case $arm in e*) engram="--engram $COPY" ;; esac
    mkdir -p "$OUT/$p-$arm"
    run "$p-$arm" "$M $engram --tokens $(prompt_dir "$p") --names $p --out /out/$p-$arm"
  done
  for arm in e1 e2 g2; do
    for f in "$OUT/$p-g1"/*.json; do
      if cmp -s "$f" "$OUT/$p-$arm/${f##*/}"; then log "same $p-$arm/${f##*/}"; else log "DIFFERS $p-$arm/${f##*/}"; fi
    done
  done
done
log "runs done"

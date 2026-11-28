#!/usr/bin/env bash
# Store replicas on the second NVMe (M.2_4, /models/nvme2), 2026-11-28: the gates ds4-native left pending
# (docs/design/serving.md, Store replicas) and the speed they buy, on ds4-native 3583e5a built in $B.
# v16 (Hyperflare GLM) is stopped for the window and started again however this ends.
#   DS4.1  ds4n-model-run, the pregate A/B settings (long-code twice, long-history; DSpark; 8,400 Slots), one store
#          then two then one: logits and logprobs must be byte-identical, and each run reports its read split.
#   GLM    ds4n-glm53-decode. Exactness at lambda 0 (c0, 64 generated, --logits-hash): one store and two must agree.
#          Speed in the served shape (202,752, lambda 0.03, counter:55, defer 4, the profile at 2.25 GiB, RAM 38):
#          c0 and c1, 256 generated, S R R S; then p39200 swept cold, 128 generated, S R.
set -uo pipefail
B=/models/nvme2/build/ds4n-3583e5a
OUT=/models/nvme2/bench/2026-11-28-replicas
P=/models/nvme2/bench/prompts
IMAGE=ds4-native-dev:2
V16=glm53-flash-hyperflare-tp2-v16
mkdir -p "$OUT"
log() { echo "$(date -Is) $*" | tee -a "$OUT/status"; }
until [ -x "$B/build/ds4n-glm53-decode" ] && [ -x "$B/build/ds4n-model-run" ] && ! pgrep -f "cmake --build build" >/dev/null; do sleep 15; done
log "tools built"
gpu=(--gpus all --ipc host --ulimit memlock=-1 --security-opt seccomp=unconfined)
base=(--user "$(id -u):$(id -g)" -e HOME=/tmp -v "$B:/src:ro" -w /src -v "$OUT:/out")
log "core and io tests"
docker run --rm "${base[@]}" --security-opt seccomp=unconfined -v /models/nvme2:/models/nvme2:ro -v /models/ds41:/models/ds41:ro "$IMAGE" \
  bash -c "build/ds4n_tests && build/ds4n_io_tests" >"$OUT/tests.out" 2>&1; log "tests exit $?"
log "stopping $V16"
docker stop "$V16" >/dev/null
trap 'log "starting $V16 again"; docker start "$V16" >/dev/null; log "window over"' EXIT
gpus_free() { until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk "{s += \$1} END {print s}")" -lt 4000 ]; do sleep 10; done; }
run() {
  local name=$1; shift
  gpus_free; log "start $name"
  docker run --rm --name "replicas-$name" "${gpu[@]}" "${base[@]}" -v /models/ds41:/models/ds41 -v /models/nvme2:/models/nvme2:ro \
    -v /models/glm53-store:/store:ro -v /models/nvme2/glm53-store:/store-b:ro -v "$P:/p:ro" "$IMAGE" bash -c "$*" >"$OUT/$name.out" 2>"$OUT/$name.err"
  log "end $name exit $?"
}
# --- DS4.1 ---
S41=/models/ds41/native/experts.ds4n; R41=/models/nvme2/ds41/experts.ds4n
M41="--backbone /models/ds41/native/backbone.safetensors --gguf /models/ds41/engram/DeepSeek-V4.1-Flash-1017-MXFP4.gguf --slots 8400 --ram-records 3000 --prior /models/ds41/baseline/maya-expert-profile.bin --ram-policy victim --dspark /models/ds41/hf-1017-mtp --steps 768 --tokens /models/ds41/native/study/prompts --names long-code,long-code,long-history"
for arm in s1 r r2 s2; do
  st=$S41; case $arm in r*) st="$S41,$R41" ;; esac
  mkdir -p "$OUT/ds41-$arm"
  run "ds41-$arm" "build/ds4n-model-run $M41 --store $st --out /out/ds41-$arm"
done
# --- GLM-5.3 ---
PROFILE=$(cat "$B/docs/bench/glm53-counter/receipts/profile.txt")
G="build/ds4n-glm53-decode --config ref/glm-5.3/config.json --backbone /store/backbone-uncensored --threads 16"
GS="--store /store/experts.ds4n"; GR="--store /store/experts.ds4n,/store-b/experts.ds4n"
EXACT="--prompt-file /p/c0.txt --generate 64 --capacity 65536 --ram-per-layer 38 --lambda 0 --eviction counter:55 --runtime-reserve-gib 2.25 --logits-hash"
SERVED="--capacity 202752 --ram-per-layer 38 --lambda 0.03 --eviction counter:55 --slot-profile $PROFILE --runtime-reserve-gib 2.25 --defer 4 --logits-hash"
run glm-exact-s "$G $GS $EXACT"
run glm-exact-r "$G $GR $EXACT"
for c in c0 c1; do
  run "glm-$c-s1" "$G $GS --prompt-file /p/$c.txt --generate 256 $SERVED"
  run "glm-$c-r1" "$G $GR --prompt-file /p/$c.txt --generate 256 $SERVED"
  run "glm-$c-r2" "$G $GR --prompt-file /p/$c.txt --generate 256 $SERVED"
  run "glm-$c-s2" "$G $GS --prompt-file /p/$c.txt --generate 256 $SERVED"
done
run glm-long-s "$G $GS --prompt-file /p/p39200.txt --generate 128 $SERVED"
run glm-long-r "$G $GR --prompt-file /p/p39200.txt --generate 128 $SERVED"
log "runs done"

#!/usr/bin/env bash
# ds4n-serve-check --store A,B (ds4-native docs/design/serving.md, Store replicas: the gate owed after
# 2026-11-28-replicas.sh): every resume scenario reads through both drives, and --expect compares the greedy
# reply with the one-store model-run dump of prose. v16 is stopped for it and started again however it ends.
set -uo pipefail
B=/models/nvme2/build/ds4n-3583e5a; OUT=/models/nvme2/bench/2026-11-28-replicas; V16=glm53-flash-hyperflare-tp2-v16
log() { echo "$(date -Is) $*" | tee -a "$OUT/status"; }
log "serve-check: stopping $V16"; docker stop "$V16" >/dev/null
trap 'log "serve-check: starting $V16 again"; docker start "$V16" >/dev/null' EXIT
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk "{s += \$1} END {print s}")" -lt 4000 ]; do sleep 10; done
SC=/models/ds41/native/serve-check
log "start serve-check-r"
docker run --rm --name replicas-serve-check --gpus all --ipc host --ulimit memlock=-1 --security-opt seccomp=unconfined \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$B:/src:ro" -w /src -v /models/ds41:/models/ds41:ro -v /models/nvme2:/models/nvme2:ro \
  ds4-native-dev:2 build/ds4n-serve-check --backbone /models/ds41/native/backbone.safetensors \
  --store /models/ds41/native/experts.ds4n,/models/nvme2/ds41/experts.ds4n --gguf /models/ds41/engram/DeepSeek-V4.1-Flash-1017-MXFP4.gguf \
  --tokens $SC/prompts/prose.tokens --system $SC/long/p60k.tokens --dspark /models/ds41/hf-1017-mtp --expect $SC/prose.logprobs.json \
  --slots 8400 --ram-records 3000 --prior /models/ds41/baseline/maya-expert-profile.bin --ram-policy victim \
  >"$OUT/serve-check-r.out" 2>"$OUT/serve-check-r.err"
log "end serve-check-r exit $?"

#!/usr/bin/env bash
# Run engram_layout.py (or, with --gate, tools/native-gate/compare_layout.py) in a throwaway
# digest-pinned python container with pinned libraries: the arrays depend on HF tokenizers'
# normalizers and NumPy's generator, so the versions are part of the result (and are recorded in it).
#
#   run.sh --checkpoint DIR --source REPO@REVISION --out FILE
#   run.sh --gate --layout FILE --gguf GGUF --checkpoint DIR
#
# Every path is mounted at the same path in the container (read-only, but the output's directory).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"  # 3.12.16-slim (numpy 2.5 needs 3.12)
PINS="tokenizers==0.23.3 numpy==2.5.4 sympy==1.14.0"  # tokenizers and numpy: Project Maya's .venv

script="$HERE/engram_layout.py"
if [ "${1:-}" = --gate ]; then
  script="$HERE/../native-gate/compare_layout.py"
  shift
fi

mounts=(-v "$HERE/..:$HERE/..:ro")
prev=""
for arg in "$@"; do
  case "$prev" in
    --checkpoint | --layout | --gguf) mounts+=(-v "$(realpath "$arg"):$(realpath "$arg"):ro") ;;
    --out) dir="$(realpath "$(dirname "$arg")")"; mounts+=(-v "$dir:$dir") ;;
  esac
  prev="$arg"
done
args=()
prev=""
for arg in "$@"; do
  case "$prev" in --checkpoint | --layout | --gguf) arg="$(realpath "$arg")" ;; --out) arg="$(realpath "$(dirname "$arg")")/$(basename "$arg")" ;; esac
  args+=("$arg")
  prev="$arg"
done

docker run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp/home "${mounts[@]}" --entrypoint bash "$IMAGE" -c \
  "pip install --quiet --no-cache-dir --user --disable-pip-version-check --no-warn-script-location $PINS && exec python -P \"\$0\" \"\$@\"" "$script" "${args[@]}"

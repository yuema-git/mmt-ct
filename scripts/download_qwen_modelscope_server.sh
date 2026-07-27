#!/usr/bin/env bash
set -euo pipefail

# A localhost proxy configured on the login shell is not reachable from a
# detached server session and causes ModelScope retries to fail.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

TARGET_ROOT="${1:-/data/models/qwen}"
TEXT_MODEL_ID="${QWEN_TEXT_MODEL_ID:-Qwen/Qwen3-8B}"
VL_MODEL_ID="${QWEN_VL_MODEL_ID:-Qwen/Qwen3-VL-8B-Instruct}"
mkdir -p "$TARGET_ROOT"

VENV="$TARGET_ROOT/.download-env"
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --upgrade pip modelscope
"$VENV/bin/python" -c "from modelscope import snapshot_download; snapshot_download('$TEXT_MODEL_ID', cache_dir='$TARGET_ROOT'); snapshot_download('$VL_MODEL_ID', cache_dir='$TARGET_ROOT')"

find "$TARGET_ROOT" -type f -print0 | sort -z | xargs -0 sha256sum > "$TARGET_ROOT/SHA256SUMS.txt"
echo "Qwen downloaded from ModelScope: $TEXT_MODEL_ID and $VL_MODEL_ID -> $TARGET_ROOT"

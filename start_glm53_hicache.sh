#!/usr/bin/env bash
# 启动 GLM-5.3-Flash + HiCache，使用本机主机内存缓存。
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common/server_utils.sh"

tag=glm53
served=GLM-5.3-Flash
expected=glm5_next
max_running=${MAX_RUNNING_REQUESTS:-8}
max_tokens=${MAX_TOTAL_TOKENS:-589824}
check_token_limits
host_budget_bytes=$((8 * 128 * 10**9))
init_hicache "$@"

args=(
    --model-path "$MODEL_PATH"
    --served-model-name "$served"
    --trust-remote-code
    --host "${HOST:-127.0.0.1}" --port "$PORT"
    --tp-size 8
    --context-length 69632
    --max-total-tokens "$max_tokens"
    --max-running-requests "$max_running"
    --chunked-prefill-size 4096
    --mem-fraction-static 0.80
    --dsa-prefill-backend tilelang
    --dsa-decode-backend tilelang
    --disable-prefill-cuda-graph
    --disable-decode-cuda-graph
    --enable-hierarchical-cache
    --hicache-size 128
    --hicache-write-policy write_through
    --hicache-io-backend kernel
    --hicache-mem-layout page_first
    --enable-metrics
    --log-level info
)
launch_hicache "${args[@]}"

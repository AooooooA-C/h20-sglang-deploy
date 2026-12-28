#!/usr/bin/env bash
# 启动 GLM-5.3-Flash + LMCache，连接独立运行的本机 MP 服务。
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common/server_utils.sh"

tag=glm53
served=GLM-5.3-Flash
expected=glm5_next
max_running=${MAX_RUNNING_REQUESTS:-8}
max_tokens=${MAX_TOTAL_TOKENS:-589824}
check_token_limits
init_lmcache_client "$@"

args=(
    --model-path "$model"
    --served-model-name "$served"
    --trust-remote-code
    --host "$host" --port "$port"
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
    --enable-lmcache
    --lmcache-config-file "$cfg"
    --enable-metrics
    --log-level info
)
launch_lmcache_client "${cli[@]}" "${args[@]}"

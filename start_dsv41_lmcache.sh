#!/usr/bin/env bash
# 启动 DeepSeek-V4.1-Flash + LMCache，连接独立运行的本机 MP 服务。
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common/server_utils.sh"

tag=dsv41
served=DeepSeek-V4.1-Flash
expected=deepseek_v41
graph_args=(--cuda-graph-max-bs-decode 64)
if [[ ${1:-} == --diagnose ]]; then
    shift
    graph_args=(--disable-prefill-cuda-graph --disable-decode-cuda-graph)
    echo "Diagnostic run: prefill/decode CUDA Graph disabled. JIT unchanged."
fi
init_lmcache_client "$@"
mq_timeout=${LMCACHE_MQ_TIMEOUT-900}  # 客户端操作超时（秒），包括 KV 注册。
[[ $mq_timeout =~ ^[1-9][0-9]{0,8}$ ]] || {
    echo "LMCACHE_MQ_TIMEOUT must be an integer in seconds (1-999999999)" >&2
    exit 2
}

# 在 H200 高吞吐配方上限制 KV 容量，排查 H20-3e 注册超时。
args=(
    --model-path "$model"
    --served-model-name "$served"
    --trust-remote-code
    --host "$host" --port "$port"
    --tp-size 8
    --ep-size 8
    --mem-fraction-static 0.8
    --attention-backend dsv4
    --moe-runner-backend flashinfer_mxfp4
    --max-total-tokens 589824
    --max-running-requests 256
    "${graph_args[@]}"
    --reasoning-parser auto
    --tool-call-parser auto
    --enable-lmcache
    --lmcache-config-file "$cfg"
    --enable-metrics
    --log-level info
)
launch_lmcache_client "${cli[@]}" "${args[@]}"

#!/usr/bin/env bash
# 启动 DeepSeek-V4.1-Flash + HiCache，使用本机主机内存缓存。
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common/server_utils.sh"

tag=dsv41
served=DeepSeek-V4.1-Flash
expected=deepseek_v41
host_budget_bytes=0  # DeepSeek 按页数比例分配，不使用固定 GB 预算。
init_hicache "$@"

# SGLang v1.0.0 H200 单机高吞吐配置。EP8 保留完整的 2304 维专家分片。
args=(
    --model-path "$MODEL_PATH"
    --served-model-name "$served"
    --trust-remote-code
    --host "${HOST:-127.0.0.1}" --port "$PORT"
    --tp-size 8
    --ep-size 8
    --mem-fraction-static 0.8
    --attention-backend dsv4
    --moe-runner-backend flashinfer_mxfp4
    --max-running-requests 256
    --cuda-graph-max-bs-decode 64
    --reasoning-parser auto
    --tool-call-parser auto
    --enable-hierarchical-cache
    --hicache-ratio "${DSV41_HICACHE_RATIO:-2}"
    --hicache-write-policy write_through
    --hicache-io-backend kernel
    --hicache-mem-layout page_first
    --enable-metrics
    --log-level info
)
launch_hicache "${args[@]}"

#!/usr/bin/env bash
# 复用原压测流程，同一批请求同时记录客户端 TTFT、服务端 TTFT、Prefill 和排队耗时。
set -euo pipefail
if [[ ${1:-} != --allow-flush ]]; then
    echo "Usage: bash $0 --allow-flush [--quick] [--lmcache-dram-only] [benchmark options]" >&2
    exit 2
fi
exec bash "$(dirname "$0")/test_benchmark.sh" "$@" --server-timing

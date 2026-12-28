#!/usr/bin/env bash
# 查看服务状态、检查缓存命中，或按指定并发和输入长度测试客户端延迟与吞吐。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PORT="${PORT:-10010}"
[[ "$PORT" =~ ^[1-9][0-9]{0,4}$ && "$PORT" -le 65535 ]] || { echo "Invalid PORT" >&2; exit 2; }
host="${HOST:-127.0.0.1}"
[[ "$host" != 0.0.0.0 ]] || host=127.0.0.1
base="http://$host:$PORT"
case "${1:-}" in
    --allow-flush|--check|--status) action="$1"; shift ;;
    *) echo "Usage: bash run_benchmark.sh --status | --check | --allow-flush [--quick] [--repeat N | --num-prompts N] [benchmark options]" >&2
       echo "Only --status leaves caches alone. For DRAM-only LMCache add --lmcache-dram-only after --quick or --allow-flush." >&2
       exit 2 ;;
esac
if [[ "$action" != --allow-flush && $# != 0 ]]; then exit 2; fi
if [[ ${1:-} == --quick ]]; then
    shift
    quick_count=(--repeat 3)
    for arg in "$@"; do
        case "${arg%%=*}" in --repeat|--num-prompts) quick_count=() ;; esac
    done
    set -- --input-len 4096 --concurrency 1 "${quick_count[@]}" "$@"
fi
for arg in "$@"; do
    case "${arg%%=*}" in --b|--ba|--bas|--base|--base-|--base-u|--base-ur|--base-url)
        echo "Use HOST and PORT instead of --base-url" >&2; exit 2 ;;
    esac
done
if ! curl --noproxy '*' -fsS --max-time 60 -o /dev/null -w 'health HTTP %{http_code}\n' "$base/health"; then
    echo "Check $base and the latest startup log in ${LOG_PATH:-logs}/" >&2
    exit 1
fi
curl --noproxy '*' -fsS "$base/server_info" | python3 -c '
import json,sys
info = json.load(sys.stdin)
import os
expected = os.getenv("BENCH_EXPECT_MODEL")
actual = info.get("served_model_name")
if expected and actual != expected:
    sys.exit(f"Expected {expected}, got {actual}")
backend = os.getenv("BENCH_EXPECT_BACKEND")
if backend and (bool(info.get("enable_lmcache")) != (backend == "lmcache")
                or bool(info.get("enable_hierarchical_cache")) != (backend == "hicache")):
    sys.exit(f"Expected backend {backend}. Check the current service.")
for k in ("served_model_name","tp_size","enable_lmcache","enable_hierarchical_cache","hicache_size",
          "ep_size","moe_runner_backend","hicache_ratio","attention_backend","mem_fraction_static",
          "context_length","chunked_prefill_size","cuda_graph_max_bs_decode","cuda_graph_backend_prefill",
          "hicache_write_policy","hicache_io_backend","hicache_mem_layout","max_running_requests",
          "max_total_num_tokens","page_size","mamba_radix_cache_strategy","mamba_track_interval"):
    print(k,info.get(k))
'
if [[ "$action" == --status ]]; then
    shopt -s nullglob
    latest=""
    for log in "${LOG_PATH:-logs}"/{glm53,dsv41}_{hicache,lmcache}_*.log; do
        if [[ ${BENCH_EXPECT_MODEL:-} == DeepSeek-V4.1-Flash && ${log##*/} != dsv41_${BENCH_EXPECT_BACKEND}_* ]]; then continue; fi
        if [[ -z "$latest" || "$log" -nt "$latest" ]]; then latest="$log"; fi
    done
    if [[ -n "$latest" ]]; then
        echo "Latest log: $latest"
        awk '/SERVER_PID=/ || (/TP0 PID/ && /Mamba Cache is allocated|KV Cache is allocated|hierarchical KV host pool|host memory for DSA indexer|host memory for hierarchical Mamba cache/)' "$latest"
    fi
    exit 0
fi
if [[ "$action" == --check ]]; then
    exec python3 check_hicache_hits.py "$base" --flush-hbm
fi
python3 -c 'import aiohttp' || { echo "Install aiohttp: python3 -m pip install aiohttp" >&2; exit 1; }
exec python3 benchmark_prefix_cache.py --allow-flush "$@" --base-url "$base"

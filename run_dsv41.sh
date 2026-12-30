#!/usr/bin/env bash
# 核对 DeepSeek 模型与缓存后端，先验证三层命中来源，再用现有计时脚本跑 18 组。
set -euo pipefail
cd "$(dirname "$0")"
usage() {
    echo "Usage: bash run_dsv41.sh hicache|lmcache --allow-flush [--keep-alive] [--no-global-warmup]" >&2
    exit 2
}
[[ $# -ge 2 && ( $1 == hicache || $1 == lmcache ) && $2 == --allow-flush ]] || usage
export BENCH_EXPECT_MODEL=DeepSeek-V4.1-Flash BENCH_EXPECT_BACKEND="$1"
opts=()
if [[ $1 == lmcache ]]; then opts+=(--lmcache-dram-only); fi
for arg in "${@:3}"; do
    case "$arg" in
        --keep-alive|--no-global-warmup) opts+=("$arg") ;;
        *) usage ;;
    esac
done
bash run_benchmark.sh --status
bash run_benchmark.sh --check
exec bash run_benchmark_timing.sh --allow-flush "${opts[@]}" --output-dir "results/dsv41/$1"

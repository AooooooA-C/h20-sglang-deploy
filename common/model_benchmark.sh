#!/usr/bin/env bash
# 核对模型与缓存后端，先验证三层命中来源，再用计时脚本跑 18 组。
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
    glm53) model=GLM-5.3-Flash ;;
    dsv41) model=DeepSeek-V4.1-Flash ;;
    *) exit 2 ;;
esac
tag=$1
shift
usage() {
    echo "Usage: bash test_${tag}.sh hicache|lmcache --allow-flush [--keep-alive] [--no-global-warmup]" >&2
    exit 2
}
[[ $# -ge 2 && ( $1 == hicache || $1 == lmcache ) && $2 == --allow-flush ]] || usage
export BENCH_EXPECT_MODEL="$model" BENCH_EXPECT_BACKEND="$1" BENCH_LOG_TAG="$tag"
opts=()
if [[ $1 == lmcache ]]; then opts+=(--lmcache-dram-only); fi
for arg in "${@:3}"; do
    case "$arg" in
        --keep-alive|--no-global-warmup) opts+=("$arg") ;;
        *) usage ;;
    esac
done
bash test_benchmark.sh --status
bash test_benchmark.sh --check
exec bash test_benchmark_timing.sh --allow-flush "${opts[@]}" --output-dir "results/$tag/$1"

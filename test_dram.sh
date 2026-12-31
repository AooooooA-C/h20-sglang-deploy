#!/usr/bin/env bash
# 仅测 HiCache 纯 DRAM 命中。每批独立预埋，用无关请求挤出 HBM 或调用补丁驱逐。
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1:-} != --allow-flush ]]; then
    echo "Usage: bash test_dram.sh --allow-flush [--quick] [--dram-eviction pressure|flush] [benchmark options]" >&2
    exit 2
fi
shift
mode=pressure
args=()
while (( $# )); do
    case "$1" in
        --dram-eviction) mode=${2:?Expected pressure or flush}; shift ;;
        --dram-eviction=*) mode=${1#*=} ;;
        --lmcache-dram-only|--cache-source*) echo "Only HiCache DRAM is supported" >&2; exit 2 ;;
        *) args+=("$1") ;;
    esac
    shift
done
export BENCH_EXPECT_BACKEND=hicache
exec bash test_benchmark_timing.sh --allow-flush "${args[@]}" --cache-source dram --dram-eviction "$mode"

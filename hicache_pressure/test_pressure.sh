#!/usr/bin/env bash
# 只对独占 HiCache 实例发送压力流量。结果、命中证据和对照数据独立存放。
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -u hicache_pressure/experiment.py "$@"

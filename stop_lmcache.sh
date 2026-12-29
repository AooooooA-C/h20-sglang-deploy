#!/usr/bin/env bash
# 停止本容器内与启动日志匹配的 MP，再检查资源。仅 --force 允许超时后强停。
set -euo pipefail
dir=$(dirname "$0")
rc=0
python3 "$dir/common/lmcache_control.py" stop "$@" || rc=$?
bash "$dir/check_lmcache.sh"
exit "$rc"

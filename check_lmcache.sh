#!/usr/bin/env bash
# 只读检查 MP、注册日志、主机 DRAM 和各卡显存。
set -euo pipefail
python3 "$(dirname "$0")/common/lmcache_control.py" check "$@"

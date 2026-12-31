#!/usr/bin/env bash
# 将原实验与压力实验的纯 DRAM 结果按输入长度、并发配对，输出到新目录。
set -euo pipefail
exec python3 "$(dirname "$0")/compare.py" "$@"

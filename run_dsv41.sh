#!/usr/bin/env bash
# 兼容旧命令。新测试请使用 test_dsv41.sh。
exec bash "$(dirname "$0")/test_dsv41.sh" "$@"

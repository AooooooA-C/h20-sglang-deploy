#!/usr/bin/env bash
# 启动 glm 的 SGLang + lmcache 推理服务。需先启动独立 MP。
export MODEL=glm
exec bash "$(dirname "$0")/start_sglang_lmcache.sh" "$@"

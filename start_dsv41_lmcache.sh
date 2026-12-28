#!/usr/bin/env bash
# 启动 deepseek 的 SGLang + lmcache 推理服务。需先启动独立 MP。
export MODEL=deepseek
exec bash "$(dirname "$0")/start_sglang_lmcache.sh" "$@"

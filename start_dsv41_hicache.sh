#!/usr/bin/env bash
# 启动 deepseek 的 SGLang + hicache 推理服务。
export MODEL=deepseek
exec bash "$(dirname "$0")/start_hicache.sh" "$@"

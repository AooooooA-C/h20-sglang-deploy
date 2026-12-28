#!/usr/bin/env bash
# 启动 glm 的 SGLang + hicache 推理服务。
export MODEL=glm
exec bash "$(dirname "$0")/start_hicache.sh" "$@"

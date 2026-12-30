#!/usr/bin/env bash
# 校验 DeepSeek-V4.1-Flash 服务和缓存命中，执行 Timing 压测并按模型和后端保存结果。
exec bash "$(dirname "$0")/common/model_benchmark.sh" dsv41 "$@"

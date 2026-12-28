#!/usr/bin/env bash
# 两个后端共用同一模型的权重、名称和注意力参数。
case ${MODEL:-glm} in
    glm)
        tag=glm53; served=GLM-5.3-Flash; expected=glm5_next
        max_running=${MAX_RUNNING_REQUESTS:-8}
        max_tokens=${MAX_TOTAL_TOKENS:-589824}
        if [[ ! $max_running =~ ^[1-9][0-9]*$ || ! $max_tokens =~ ^[1-9][0-9]*$ ]]; then
            echo "MAX_RUNNING_REQUESTS and MAX_TOTAL_TOKENS must be positive integers" >&2
            exit 2
        fi
        if (( max_tokens < max_running * 65537 )); then
            echo "Warning: token budget below $max_running independent 64K inputs plus one output token each." >&2
        fi
        model_args=(--tp-size 8 --context-length 69632 --max-total-tokens "$max_tokens"
                    --max-running-requests "$max_running" --chunked-prefill-size 4096
                    --mem-fraction-static 0.80 --dsa-prefill-backend tilelang
                    --dsa-decode-backend tilelang --disable-prefill-cuda-graph
                    --disable-decode-cuda-graph)
        hicache_capacity=(--hicache-size 128)
        ;;
    deepseek)
        tag=dsv41; served=DeepSeek-V4.1-Flash; expected=deepseek_v41
        # SGLang v1.0.0: deepseek-v4_1.jsx, H200 / Flash / single / high-throughput.
        # EP8 keeps each 2304-wide expert intact for MXFP4 CUTLASS.
        model_args=(--tp-size 8 --ep-size 8 --mem-fraction-static 0.8
                    --attention-backend dsv4 --moe-runner-backend flashinfer_mxfp4
                    --max-running-requests 256 --cuda-graph-max-bs-decode 64
                    --reasoning-parser auto --tool-call-parser auto)
        hicache_capacity=(--hicache-ratio "${DSV41_HICACHE_RATIO:-2}")
        ;;
    *) echo "Use MODEL=glm or MODEL=deepseek" >&2; exit 2 ;;
esac
export EXPECTED_MODEL_TYPE="$expected"

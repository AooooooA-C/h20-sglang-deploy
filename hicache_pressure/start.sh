#!/usr/bin/env bash
# 独立启动压力实验服务，固定 GPU token 池，保留两个模型各自的推理参数。
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
source "$SCRIPT_DIR/common/server_utils.sh"
# The common background launcher re-execs this script with the model path.
if [[ -z ${GLM_RUN_LOG:-} ]]; then
    export PRESSURE_MODEL=${1:-}
    if (( $# )); then shift; fi
fi
tag=$PRESSURE_MODEL
max_tokens=${PRESSURE_MAX_TOKENS:-589824}
[[ $max_tokens =~ ^[1-9][0-9]*$ ]] || exit 2
case "$tag" in
    glm53)
        served=GLM-5.3-Flash
        expected=glm5_next
        gb=${PRESSURE_GLM_GB:-128}
        [[ $gb =~ ^[1-9][0-9]*$ ]] || exit 2
        host_budget_bytes=$((8 * gb * 1000000000))
        model_args=(--context-length 69632 --max-running-requests 8
            --chunked-prefill-size 4096 --dsa-prefill-backend tilelang
            --dsa-decode-backend tilelang --disable-prefill-cuda-graph
            --disable-decode-cuda-graph --hicache-size "$gb")
        ;;
    dsv41)
        served=DeepSeek-V4.1-Flash
        expected=deepseek_v41
        host_budget_bytes=0
        ratio=${PRESSURE_DSV41_RATIO:-4}
        [[ $ratio =~ ^[0-9]+([.][0-9]+)?$ ]] && awk -v r="$ratio" 'BEGIN{exit !(r>=3)}' || {
            echo "Pressure experiment requires PRESSURE_DSV41_RATIO >= 3" >&2
            exit 2
        }
        model_args=(--ep-size 8 --attention-backend dsv4 --moe-runner-backend flashinfer_mxfp4
            --max-running-requests 256 --cuda-graph-max-bs-decode 64
            --reasoning-parser auto --tool-call-parser auto --hicache-ratio "$ratio")
        ;;
    *) echo "Usage: bash hicache_pressure/start.sh glm53|dsv41 [--background] [model_path]" >&2; exit 2 ;;
esac
export LOG_PATH="${PRESSURE_LOG_PATH:-$SCRIPT_DIR/logs/hicache_pressure}"
init_hicache "$@"
launch_hicache --model-path "$MODEL_PATH" --served-model-name "$served" --trust-remote-code \
    --host "${HOST:-127.0.0.1}" --port "$PORT" --tp-size 8 --mem-fraction-static 0.80 \
    --max-total-tokens "$max_tokens" "${model_args[@]}" --enable-hierarchical-cache \
    --hicache-write-policy write_through --hicache-io-backend kernel --hicache-mem-layout page_first \
    --enable-metrics --log-level info

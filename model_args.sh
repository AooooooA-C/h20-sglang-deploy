#!/usr/bin/env bash
# 两个后端共用同一模型的权重、名称和注意力参数。
case ${MODEL:-glm} in
    glm) tag=glm53; served=GLM-5.3-Flash; expected=glm5_next
         attention=(--dsa-prefill-backend tilelang --dsa-decode-backend tilelang) ;;
    deepseek) tag=dsv41; served=DeepSeek-V4.1-Flash; expected=deepseek_v41
              attention=(--attention-backend dsv4) ;;
    *) echo "Use MODEL=glm or MODEL=deepseek" >&2; exit 2 ;;
esac
export EXPECTED_MODEL_TYPE="$expected"

#!/usr/bin/env bash
# 选择 TileLang 或 Q8 及 CUDA Graph 配置，启动 GLM-5.3-Flash 高吞吐对照服务。
# SGLang v1.0.0 GLM-5.3-Flash FP8, unified H200 high-throughput recipe.
# https://github.com/sgl-project/sglang/blob/v1.0.0/docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx#L1331-L1352
set -euo pipefail

usage() {
    cat <<'HELP'
bash start_glm53_high_throughput.sh [options] [model_directory]
  Default: H20 benchmark limits, BF16 KV + TileLang, SGLang graph defaults.
  --q8          BF16 KV + FlashMLA Q8 sparse prefill (SM90), TileLang decode
  --bcg         Explicitly enable breakable prefill CUDA graphs
  --cookbook    Use H200 L1+L2 recipe (32 GB per rank, omit H20 test limits)
  --background  Write a timestamped log, print PID and return
  --dry-run     Print the command without starting the server
  -h, --help    Show this help
Default model /home/models/GLM-5.3-Flash, HOST=127.0.0.1, PORT=10010.
Stop any service using these eight GPUs before launching. For the DRAM test,
install the source patch once with bash patch_hbm.sh before starting the server.
HELP
}

profile=h20
prefill=tilelang
graph=auto
background=0
dry_run="${DRY_RUN:-0}"
model="${MODEL_PATH:-/home/models/GLM-5.3-Flash}"
model_set=0
for opt in "$@"; do
    case "$opt" in
        --q8) prefill=flashmla_sparse_q8 ;;
        --bcg) graph=breakable ;;
        --cookbook) profile=cookbook ;;
        --background) background=1 ;;
        --dry-run) dry_run=1 ;;
        -h|--help) usage; exit 0 ;;
        -*) echo "Unknown option: $opt" >&2; usage >&2; exit 2 ;;
        *) if (( model_set )); then usage >&2; exit 2; fi
           model="$opt"; model_set=1 ;;
    esac
done
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONUNBUFFERED=1
host="${HOST:-127.0.0.1}"
port="${PORT:-10010}"
args=(
    --model-path "$model"
    --tp-size 8 --ep-size 8
    --kv-cache-dtype bfloat16
    --dsa-prefill-backend "$prefill"
    --dsa-decode-backend tilelang
    --moe-runner-backend deep_gemm
    --mamba-full-memory-ratio 0.9
    --enable-hierarchical-cache
    --host "$host" --port "$port"
)
if [[ "$graph" == breakable ]]; then
    args+=(--cuda-graph-backend-prefill breakable)
fi
if [[ "$profile" == cookbook ]]; then
    budget=32
else
    # Match the existing H20 test workload, not the H200 recipe's memory limits.
    budget=128
    args+=(
        --served-model-name GLM-5.3-Flash
        --context-length 69632 --max-running-requests 8
        --max-total-tokens 589824 --chunked-prefill-size 4096
        --mem-fraction-static 0.80
        --hicache-write-policy write_through
        --hicache-io-backend kernel --hicache-mem-layout page_first
        --enable-metrics
    )
fi
args+=(--hicache-size "$budget")
show_command() {
    echo "profile=$profile prefill=$prefill graph=$graph HiCache=${budget}GB/rank"
    printf '%q ' sglang serve "${args[@]}"
    echo
}
show_command
if [[ "$dry_run" == 1 ]]; then exit 0; fi
command -v sglang >/dev/null || { echo "Run inside the SGLang v1.0.0 container." >&2; exit 1; }
ulimit -l unlimited || { echo "Check Docker --ulimit memlock=-1:-1" >&2; exit 1; }
python3 - "$model" "$prefill" "$budget" <<'PY'
import json, sys
from importlib.metadata import version
from pathlib import Path
import torch

root = Path(sys.argv[1])
if version("sglang").split("+")[0] != "1.0.0":
    sys.exit("Expected SGLang v1.0.0")
if not (root/"config.json").is_file() or not any(root.glob("*.safetensors")):
    sys.exit(f"Expected local GLM-5.3-Flash weights at {root}")
cfg = json.loads((root/"config.json").read_text())
if cfg.get("model_type") != "glm5_next":
    sys.exit("Expected GLM-5.3-Flash (glm5_next)")
for index in root.glob("*.safetensors.index.json"):
    for name in set(json.loads(index.read_text())["weight_map"].values()):
        if not (root/name).is_file():
            sys.exit(f"Missing shard: {name}")
if torch.cuda.device_count() != 8:
    sys.exit("Expected exactly eight visible GPUs")
caps = [torch.cuda.get_device_capability(i) for i in range(8)]
print("GPU:", torch.cuda.get_device_name(0), "capabilities:", caps)
if sys.argv[2] == "flashmla_sparse_q8":
    if any(cap != (9, 0) for cap in caps):
        sys.exit("Q8 sparse prefill requires SM90. Retry without --q8.")
    from sglang.kernels.ops.attention.sparse_mla_q8kv8_prefill_sm90 import sparse_mla_q8kv8_prefill_fwd
for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
    if Path(f).is_file():
        limit = Path(f).read_text().strip()
        if limit.isdecimal() and int(limit) <= int(sys.argv[3])*8*10**9:
            sys.exit("Container memory limit too low for HiCache and runtime")
        break
PY

dir="${LOG_PATH:-$PWD/logs}"
mkdir -p "$dir"
log="$dir/glm53_hicache_${profile}_${prefill}_${graph}_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "Log: $log"
show_command >"$log"
if (( background )); then
    nohup sglang serve "${args[@]}" </dev/null >>"$log" 2>&1 &
    pid=$!
    echo "SERVER_PID=$pid" | tee -a "$log"
    echo "Startup pending. Follow: tail -f \"$log\""
else
    echo "SERVER_PID=$$" >>"$log"
    exec sglang serve "${args[@]}" > >(tee -a "$log") 2>&1
fi

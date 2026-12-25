#!/usr/bin/env bash
set -euo pipefail

background=0
while [[ ${1:-} == --* ]]; do
    case "$1" in
        --background) background=1 ;;
        --no-admin-key)
            case "${HOST:-127.0.0.1}" in
                127.0.0.1|localhost) unset SGLANG_ADMIN_API_KEY ;;
                *) echo "--no-admin-key requires HOST=127.0.0.1 or localhost" >&2; exit 2 ;;
            esac ;;
        *) break ;;
    esac
    shift
done
if [[ $# -gt 1 || ${1:-} == --* ]]; then
    echo "Usage: bash $0 [--background] [--no-admin-key] [/path/to/GLM-5.3-Flash]" >&2
    exit 1
fi
MODEL_PATH="${1:-${MODEL_PATH:-/home/models/GLM-5.3-Flash}}"
LOG_PATH="${LOG_PATH:-$PWD/logs}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
PORT="${PORT:-10010}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-8}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-589824}"
if [[ ! $MAX_RUNNING_REQUESTS =~ ^[1-9][0-9]*$ || ! $MAX_TOTAL_TOKENS =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_RUNNING_REQUESTS and MAX_TOTAL_TOKENS must be positive integers" >&2
    exit 1
fi
if (( MAX_TOTAL_TOKENS < MAX_RUNNING_REQUESTS * 65537 )); then
    echo "Warning: token budget below $MAX_RUNNING_REQUESTS independent 64K inputs plus one output token each." >&2
fi
args=(
    --model-path "$MODEL_PATH"
    --served-model-name GLM-5.3-Flash
    --trust-remote-code
    --host "${HOST:-127.0.0.1}" --port "$PORT"
    --tp-size 8
    --context-length 69632
    --max-total-tokens "$MAX_TOTAL_TOKENS"
    --max-running-requests "$MAX_RUNNING_REQUESTS"
    --chunked-prefill-size 4096
    --mem-fraction-static 0.80
    --dsa-prefill-backend tilelang
    --dsa-decode-backend tilelang
    --enable-hierarchical-cache
    --hicache-size 128
    --hicache-write-policy write_through
    --hicache-io-backend kernel
    --hicache-mem-layout page_first
    --disable-prefill-cuda-graph
    --disable-decode-cuda-graph
    --enable-metrics
    --log-level info
)
printf '%q ' PYTHONUNBUFFERED=1 sglang serve "${args[@]}"
echo
if [[ -n ${SGLANG_ADMIN_API_KEY:-} ]]; then
    echo "Admin key inherited. Cache requests need the same key. For local keyless startup use --no-admin-key."
else
    echo "No admin key inherited."
fi
if [[ ${DRY_RUN:-0} == 1 ]]; then exit 0; fi

mkdir -p "$LOG_PATH"
LOG_FILE="${GLM_RUN_LOG:-$LOG_PATH/glm53_hicache_$(date +%Y%m%d_%H%M%S)_$$.log}"
echo "Log: $LOG_FILE"
if (( background )); then
    # Keep the launcher alive to record the server's final exit code.
    nohup env GLM_RUN_LOG="$LOG_FILE" bash "$0" "$MODEL_PATH" </dev/null >>"$LOG_FILE" 2>&1 &
    echo "Launcher PID: $! (startup pending). Follow: tail -f \"$LOG_FILE\""
    exit 0
fi
if [[ -z ${GLM_RUN_LOG:-} ]]; then
    # Ctrl+C should reach SGLang without cutting off the log writer.
    exec > >(trap '' INT TERM; exec tee -a "$LOG_FILE") 2>&1
fi
signal=none
phase=preflight
trap 'signal=SIGINT' INT
trap 'signal=SIGTERM' TERM
trap 'rc=$?; echo "[$(date -Is)] EXIT phase=$phase code=$rc launcher_signal=$signal"' EXIT
echo "[$(date -Is)] START model=$MODEL_PATH"
ulimit -l unlimited || { echo "Cannot raise memlock; check container --ulimit memlock=-1:-1" >&2; exit 1; }
echo "memlock (KiB): $(ulimit -l)"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
python3 - "$MODEL_PATH" <<'PY'
import json, sys
from pathlib import Path
from importlib.metadata import version
import torch

root = Path(sys.argv[1])
if json.loads((root/'config.json').read_text()).get('model_type') != 'glm5_next':
    sys.exit('Expected GLM-5.3-Flash (glm5_next). Check the model path.')
if not any(root.glob('*.safetensors')):
    sys.exit('No safetensors found')
for index in root.glob('*.safetensors.index.json'):
    for name in set(json.loads(index.read_text())['weight_map'].values()):
        if not (root/name).is_file():
            sys.exit('Missing shard: '+name)
v = version('sglang')
print('SGLang',v,'torch',torch.__version__,'CUDA',torch.version.cuda,'GPUs',torch.cuda.device_count())
if v.split('+')[0] != '1.0.0' or torch.cuda.device_count()!=8:
    sys.exit('Expected SGLang 1.0.0 and 8 visible GPUs')
budget = 128 * 8 * 10**9
for path in ('/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory/memory.limit_in_bytes'):
    limit = Path(path)
    if limit.is_file():
        value = limit.read_text().strip()
        print(path, value)
        if value.isdecimal() and int(value) <= budget:
            sys.exit('Container memory limit too low for 8 x 128 GB plus runtime.')
        break
else:
    print('WARNING: cgroup limit unavailable')
PY

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ${ENABLE_HBM_FLUSH:-0} == 1 ]]; then
    overlay="$(python3 "$SCRIPT_DIR/hbm/prepare.py")"
    export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
    python3 - "$overlay" <<'PY'
from pathlib import Path
import sys
import sglang.srt.managers.hbm_control as hbm
from sglang.srt.utils.auth import AUTH_LEVELS, AuthLevel
if Path(hbm.__file__).resolve().parents[3] != Path(sys.argv[1]).resolve():
    sys.exit("Unexpected SGLang overlay path")
if AUTH_LEVELS.get("/flush_hbm_cache") != AuthLevel.ADMIN_OPTIONAL:
    sys.exit("Unexpected HBM route policy")
print("HBM overlay:", sys.argv[1])
PY
fi
phase=serve
if [[ -n ${GLM_RUN_LOG:-} ]]; then
    PYTHONUNBUFFERED=1 sglang serve "${args[@]}" &
    server_pid=$!
    echo "[$(date -Is)] SERVER_PID=$server_pid"
    wait "$server_pid"
else
    echo "Foreground service: Ctrl+C stops SGLang."
    PYTHONUNBUFFERED=1 sglang serve "${args[@]}"
fi

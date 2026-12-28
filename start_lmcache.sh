#!/usr/bin/env bash
# 启动本机 LMCache 内存缓存进程和 SGLang 服务，退出时清理本次启动的进程。
set -euo pipefail
source "$(dirname "$0")/model_args.sh"
mode=foreground
case ${1:-} in
    --verify|--background|--dry-run) mode=$1; shift ;;
esac
if [[ $# -gt 1 || ${1:-} == -* ]]; then
    echo "Usage: bash $0 [--verify|--background|--dry-run] [model_path]" >&2
    exit 2
fi
model=${1:-${MODEL_PATH:-/home/models/$served}}
host=${HOST:-127.0.0.1}
port=${PORT:-10010}
mp=${LMCACHE_PORT:-5556}
http=${LMCACHE_HTTP_PORT:-18080}
for p in "$port" "$mp" "$http"; do
    [[ $p =~ ^[1-9][0-9]{0,4}$ && $p -le 65535 ]] || { echo "Invalid port $p"; exit 2; }
done
[[ $mp != "$http" && $port != "$mp" && $port != "$http" ]] || exit 2
venv=${LMCACHE_VENV:-/opt/sglang100-lmcache059-mp}
client="$venv/client"
# The official integrated image can also be selected via LMCACHE_VENV=/opt/sglang.
if [[ "$venv" == /opt/sglang ]]; then client="$venv"; fi
cli=("$client/bin/python3" -m sglang.cli.main serve)
logdir=${LOG_PATH:-$PWD/logs}
log=${LMC_RUN_LOG:-$logdir/${tag}_lmcache_$(date +%Y%m%d_%H%M%S)_$$.log}
cfg=${log%.log}.yaml
daemon=("$venv/bin/lmcache" server --host 127.0.0.1 --port "$mp" --http-host 127.0.0.1 --http-port "$http"
        --chunk-size 256 --l1-size-gb 953.67431640625 --eviction-policy LRU)
engine=("${cli[@]}" --model-path "$model" --served-model-name "$served" --trust-remote-code
        --host "$host" --port "$port" --tp-size 8 --context-length 69632
        --max-total-tokens "${MAX_TOTAL_TOKENS:-589824}" --max-running-requests "${MAX_RUNNING_REQUESTS:-8}"
        --chunked-prefill-size 4096 --mem-fraction-static 0.80
        "${attention[@]}"
        --enable-lmcache --lmcache-config-file "$cfg"
        --disable-prefill-cuda-graph --disable-decode-cuda-graph --enable-metrics --log-level info)
if [[ $mode != --verify ]]; then
    printf '%q ' "${daemon[@]}"; echo
    printf '%q ' "${engine[@]}"; echo
fi
if [[ $mode == --dry-run || ( $mode != --verify && ${DRY_RUN:-0} == 1 ) ]]; then exit 0; fi
[[ -x "$client/bin/python3" && -x "$venv/bin/lmcache" ]] || { echo "Run bash setup_lmcache.sh first"; exit 1; }
if [[ $mode != --verify ]]; then
    mkdir -p "$logdir"
    echo "Log: $log"
    if [[ $mode == --background ]]; then
        nohup env LMC_RUN_LOG="$log" bash "$0" "$model" </dev/null >>"$log" 2>&1 &
        echo "Launcher PID: $! (startup pending). Stop both: kill -TERM $!"
        exit 0
    fi
    if [[ -z ${LMC_RUN_LOG:-} ]]; then exec > >(trap '' INT TERM; exec tee -a "$log") 2>&1; fi
fi
export VIRTUAL_ENV="$client" PATH="$client/bin:$PATH" PYTHONNOUSERSITE=1
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python3 - "$mode" "$model" "$host" "$port" "$mp" "$http" <<'PY'
import json, os, socket, sys
from pathlib import Path
from importlib.metadata import version
import torch, grpc
import lmcache.cuda_ops
print("SGLang Python", sys.executable, "grpcio", grpc.__version__)
from lmcache.integration.sglang.unified_kv_adapter import SGLangUnifiedKVAdapter
from sglang.srt.mem_cache.storage.lmcache.lmcache_unified_radix_cache import LMCacheUnifiedRadixCache
for name, want in [('sglang','1.0.0'), ('lmcache','0.5.9')]:
    print(name, version(name))
    if version(name).split('+')[0] != want:
        sys.exit(f'Expected {name} {want}')
print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'GPUs', torch.cuda.device_count())
if torch.cuda.device_count() != 8:
    sys.exit('Expected 8 GPUs')
if sys.argv[1] != '--verify':
    root = Path(sys.argv[2])
    if json.loads((root/'config.json').read_text()).get('model_type') != os.environ["EXPECTED_MODEL_TYPE"] or not any(root.glob('*.safetensors')):
        sys.exit('Check MODEL and weights')
    for addr, port in zip([sys.argv[3], '127.0.0.1', '127.0.0.1'], sys.argv[4:]):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((addr, int(port)))
    budget = 8 * 128 * 10**9
    available = int(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')).split()[1])*1024
    limit = Path('/sys/fs/cgroup/memory.max')
    if limit.exists() and limit.read_text().strip().isdigit():
        available = min(available, int(limit.read_text()) - int(limit.with_name('memory.current').read_text()))
    print('LMCache shared budget (bytes)', budget, 'available', available)
    if available <= budget:
        sys.exit('Insufficient available memory. Stop the previous service first.')
PY
"$venv/bin/lmcache" server --help | grep -F -- '--l1-size-gb' >/dev/null
"${cli[@]}" --help | grep -F -- '--lmcache-config-file' >/dev/null
if [[ $mode == --verify ]]; then echo "Verified imports and CLI flags"; exit 0; fi
ulimit -l unlimited
printf 'mp_host: 127.0.0.1\nmp_port: %s\n' "$mp" > "$cfg"
cleanup() {
    rc=$?
    trap - EXIT INT TERM
    for pid in ${server_pid:-} ${daemon_pid:-}; do
        kill -TERM "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    echo "[$(date -Is)] EXIT code=$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
VIRTUAL_ENV="$venv" PATH="$venv/bin:$PATH" "${daemon[@]}" &
daemon_pid=$!
echo "[$(date -Is)] LAUNCHER_PID=$$ LMCACHE_PID=$daemon_pid"
python3 - "$mp" "$daemon_pid" <<'PY'
import os, socket, sys, time
for _ in range(300):
    os.kill(int(sys.argv[2]), 0)
    try:
        with socket.create_connection(('127.0.0.1', int(sys.argv[1])), timeout=1):
            break
    except OSError:
        time.sleep(1)
else:
    sys.exit('LMCache MP port timed out')
PY
kill -0 "$daemon_pid"
"${engine[@]}" &
server_pid=$!
echo "[$(date -Is)] SERVER_PID=$server_pid"
wait -n "$daemon_pid" "$server_pid"

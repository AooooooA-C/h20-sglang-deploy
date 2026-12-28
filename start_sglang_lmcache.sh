#!/usr/bin/env bash
# 仅启动 SGLang，连接已运行的本机 LMCache MP，退出时不操作 MP 进程。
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
log=$logdir/${tag}_lmcache_$(date +%Y%m%d_%H%M%S)_$$.log
cfg=${log%.log}.yaml
engine=("${cli[@]}" --model-path "$model" --served-model-name "$served" --trust-remote-code
        --host "$host" --port "$port" --tp-size 8 --context-length 69632
        --max-total-tokens "${MAX_TOTAL_TOKENS:-589824}" --max-running-requests "${MAX_RUNNING_REQUESTS:-8}"
        --chunked-prefill-size 4096 --mem-fraction-static 0.80
        "${attention[@]}"
        --enable-lmcache --lmcache-config-file "$cfg"
        --disable-prefill-cuda-graph --disable-decode-cuda-graph --enable-metrics --log-level info)
if [[ $mode != --verify ]]; then
    printf '%q ' "${engine[@]}"; echo
fi
if [[ $mode == --dry-run || ( $mode != --verify && ${DRY_RUN:-0} == 1 ) ]]; then exit 0; fi
[[ -x "$client/bin/python3" ]] || { echo "Run bash setup_lmcache.sh first"; exit 1; }
export VIRTUAL_ENV="$client" PATH="$client/bin:$PATH" PYTHONNOUSERSITE=1
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# 本机预热请求绕过代理，同时保留已有的外网代理与例外列表。
export no_proxy="127.0.0.1,localhost,::1,$host${no_proxy:+,$no_proxy}${NO_PROXY:+,$NO_PROXY}"
export NO_PROXY="$no_proxy"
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
        sys.exit('Check model_type and safetensors for the selected model')
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((sys.argv[3], int(sys.argv[4])))
    import time
    deadline = time.monotonic() + 300
    print("Waiting for LMCache MP and HTTP ports", *sys.argv[5:])
    while True:
        try:
            for port in sys.argv[5:]:
                with socket.create_connection(('127.0.0.1', int(port)), timeout=1):
                    pass
            break
        except OSError as exc:
            if time.monotonic() >= deadline:
                sys.exit(f'LMCache port {port} unavailable: {exc}. Check start_lmcache.sh logs.')
            time.sleep(1)
PY
"${cli[@]}" --help | grep -F -- '--lmcache-config-file' >/dev/null
if [[ $mode == --verify ]]; then echo "Verified imports and CLI flags"; exit 0; fi
ulimit -l unlimited
mkdir -p "$logdir"
printf 'mp_host: 127.0.0.1\nmp_port: %s\n' "$mp" > "$cfg"
echo "Log: $log"
if [[ $mode == --background ]]; then
    nohup "${engine[@]}" </dev/null >>"$log" 2>&1 &
    pid=$!
    echo "SERVER_PID=$pid" | tee -a "$log"
    echo "Startup pending. Stop engine: kill -TERM $pid"
else
    echo "SERVER_PID=$$" | tee -a "$log"
    exec "${engine[@]}" > >(tee -a "$log") 2>&1
fi

#!/usr/bin/env bash
# 供模型入口 source。处理命令行、环境检查、日志和服务进程，不选择模型推理参数。

check_token_limits() {
    if [[ ! $max_running =~ ^[1-9][0-9]*$ || ! $max_tokens =~ ^[1-9][0-9]*$ ]]; then
        echo "MAX_RUNNING_REQUESTS and MAX_TOTAL_TOKENS must be positive integers" >&2
        exit 2
    fi
    if (( max_tokens < max_running * 65537 )); then
        echo "Warning: token budget below $max_running independent 64K inputs plus one output token each." >&2
    fi
}

init_hicache() {
    background=0
    if [[ ${1:-} == --background ]]; then
        background=1
        shift
    fi
    if [[ $# -gt 1 || ${1:-} == --* ]]; then
        echo "Usage: bash $0 [--background] [/path/to/model]" >&2
        exit 1
    fi
    MODEL_PATH="${1:-${MODEL_PATH:-/home/models/$served}}"
    LOG_PATH="${LOG_PATH:-$PWD/logs}"
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    PORT="${PORT:-10010}"
    export no_proxy="127.0.0.1,localhost,::1,${HOST:-127.0.0.1}${no_proxy:+,$no_proxy}${NO_PROXY:+,$NO_PROXY}"
    export NO_PROXY="$no_proxy"
}

launch_hicache() {
    printf '%q ' PYTHONUNBUFFERED=1 sglang serve "$@"
    echo
    if [[ ${DRY_RUN:-0} == 1 ]]; then exit 0; fi

    mkdir -p "$LOG_PATH"
    LOG_FILE="${GLM_RUN_LOG:-$LOG_PATH/${tag}_hicache_$(date +%Y%m%d_%H%M%S)_$$.log}"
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
    python3 - "$MODEL_PATH" "$expected" "$host_budget_bytes" <<'PY'
import json, sys
from pathlib import Path
from importlib.metadata import version
import torch

root = Path(sys.argv[1])
if json.loads((root/'config.json').read_text()).get('model_type') != sys.argv[2]:
    sys.exit('Unexpected model type. Check the launch script and weights.')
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
budget = int(sys.argv[3])
for path in ('/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory/memory.limit_in_bytes'):
    limit = Path(path)
    if limit.is_file():
        value = limit.read_text().strip()
        print(path, value)
        if budget > 0 and value.isdecimal() and int(value) <= budget:
            sys.exit('Container memory limit too low for 8 x 128 GB plus runtime.')
        break
else:
    print('WARNING: cgroup limit unavailable')
PY

    if [[ ${ENABLE_HBM_FLUSH:-0} == 1 || ${LOG_CACHE_HITS:-0} == 1 ]]; then
        local -a overlay_args=()
        if [[ ${ENABLE_HBM_FLUSH:-0} != 1 ]]; then
            overlay_args+=(--log-only)
        elif [[ ${LOG_CACHE_HITS:-0} == 1 ]]; then
            overlay_args+=(--log-hits)
        fi
        overlay="$(python3 "$SCRIPT_DIR/hbm/prepare.py" "${overlay_args[@]}")"
        export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
        python3 - "$overlay" "${ENABLE_HBM_FLUSH:-0}" "${LOG_CACHE_HITS:-0}" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1]).resolve()
if sys.argv[2] == "1":
    import sglang.srt.managers.hbm_control as hbm
    from sglang.srt.utils.auth import AUTH_LEVELS, AuthLevel
    if Path(hbm.__file__).resolve().parents[3] != root:
        sys.exit("Unexpected SGLang overlay path")
    if AUTH_LEVELS.get("/flush_hbm_cache") != AuthLevel.ADMIN_OPTIONAL:
        sys.exit("Unexpected HBM route policy")
    print("HBM overlay:", root)
if sys.argv[3] == "1":
    import sglang.srt.managers.schedule_batch as batch
    if Path(batch.__file__).resolve().parents[3] != root:
        sys.exit("Cache hit logging overlay not loaded")
    print("Cache hit logging enabled (TP0):", root)
PY
    fi
    phase=serve
    if [[ -n ${GLM_RUN_LOG:-} ]]; then
        PYTHONUNBUFFERED=1 sglang serve "$@" &
        server_pid=$!
        echo "[$(date -Is)] SERVER_PID=$server_pid"
        wait "$server_pid"
    else
        echo "Foreground service: Ctrl+C stops SGLang."
        PYTHONUNBUFFERED=1 sglang serve "$@"
    fi
}

init_lmcache_client() {
    mq_timeout=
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
}

launch_lmcache_client() {
    if [[ $mode != --verify ]]; then
        printf '%q ' "$@"; echo
        if [[ -n $mq_timeout ]]; then
            echo "Requested lmcache.mp.mq_timeout=${mq_timeout}s"
        fi
    fi
    if [[ $mode == --dry-run || ( $mode != --verify && ${DRY_RUN:-0} == 1 ) ]]; then exit 0; fi
    [[ -x "$client/bin/python3" ]] || { echo "Run bash setup_lmcache.sh first"; exit 1; }
    export VIRTUAL_ENV="$client" PATH="$client/bin:$PATH" PYTHONNOUSERSITE=1
    export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    # 本机预热请求绕过代理，同时保留已有的外网代理与例外列表。
    export no_proxy="127.0.0.1,localhost,::1,$host${no_proxy:+,$no_proxy}${NO_PROXY:+,$NO_PROXY}"
    export NO_PROXY="$no_proxy"
    EXPECTED_MODEL_TYPE="$expected" python3 - "$mode" "$model" "$host" "$port" "$mp" "$http" <<'PY'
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
    if [[ -n $mq_timeout ]]; then
        printf 'extra_config:\n  lmcache.mp.mq_timeout: %s\n' "$mq_timeout" >> "$cfg"
        # LMCACHE_EXTRA_CONFIG replaces the entire YAML mapping in LMCache v0.5.9.
        python3 - "$cfg" "$mq_timeout" <<'PY' 2>&1 | tee -a "$log"
import sys
from lmcache.v1.client.client_config import load_mp_client_config

config = load_mp_client_config(config_file_path=sys.argv[1])
timeout = float(config.get_extra_config_value("lmcache.mp.mq_timeout", 300))
print(f"Effective lmcache.mp.mq_timeout={timeout:g}s (config: {sys.argv[1]})")
if timeout != float(sys.argv[2]):
    sys.exit("Unexpected MQ timeout. Check LMCACHE_EXTRA_CONFIG, which overrides the YAML.")
PY
    fi
    if [[ $mode == --background ]]; then
        nohup "$@" </dev/null >>"$log" 2>&1 &
        pid=$!
        echo "SERVER_PID=$pid" | tee -a "$log"
        echo "Startup pending. Stop engine: kill -TERM $pid"
    else
        echo "SERVER_PID=$$" | tee -a "$log"
        exec "$@" > >(tee -a "$log") 2>&1
    fi
}

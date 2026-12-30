#!/usr/bin/env bash
# 单独启动 LMCache MP，保留共享 DRAM 池，独立于 SGLang 的生命周期。
set -euo pipefail
usage() {
    echo "Usage: bash $0 [--verify|--background|--dry-run] [--no-l1-use-lazy]" >&2
    exit 2
}
mode=foreground
allocator=default
for arg in "$@"; do
    case "$arg" in
        --verify|--background|--dry-run)
            [[ $mode == foreground ]] || usage
            mode=$arg ;;
        --no-l1-use-lazy)
            [[ $allocator == default ]] || usage
            allocator=non-lazy ;;
        *) usage ;;
    esac
done
mp=${LMCACHE_PORT:-5556}
http=${LMCACHE_HTTP_PORT:-18080}
for p in "$mp" "$http"; do
    [[ $p =~ ^[1-9][0-9]{0,4}$ && $p -le 65535 ]] || { echo "Invalid port $p"; exit 2; }
done
[[ $mp != "$http" ]] || { echo "MP and HTTP ports must differ"; exit 2; }
venv=${LMCACHE_VENV:-/opt/sglang100-lmcache059-mp}
logdir=${LOG_PATH:-$PWD/logs}
log=$logdir/lmcache_mp_$(date +%Y%m%d_%H%M%S)_$$.log
# Whole-node decimal GB. LMCache's --l1-size-gb takes GiB.
dram_gb=${LMCACHE_DRAM_GB-1024}
[[ $dram_gb =~ ^[1-9][0-9]{0,8}$ ]] || {
    echo "LMCACHE_DRAM_GB must be a positive integer (1-999999999 GB)" >&2
    exit 2
}
budget_bytes=${dram_gb}000000000
l1_gib=$(LC_ALL=C awk -v bytes="$budget_bytes" 'BEGIN {printf "%.17g", bytes / 1073741824}')
pool_info="LMCache shared DRAM: $dram_gb GB ($budget_bytes bytes, $l1_gib GiB)"
nodes=${LMCACHE_NUMA_NODES:-0,1,2,3}
numa=()
if [[ $nodes != off ]]; then
    numa=(numactl "--interleave=$nodes")
fi
pool_info+=" NUMA interleave=$nodes"
daemon=("${numa[@]}" "$venv/bin/lmcache" server --host 127.0.0.1 --port "$mp" --http-host 127.0.0.1 --http-port "$http"
        --chunk-size 256 --l1-size-gb "$l1_gib" --eviction-policy LRU)
if [[ $allocator == non-lazy ]]; then
    daemon+=(--no-l1-use-lazy)
    pool_info+=" allocator=non-lazy (--no-l1-use-lazy)"
fi
if [[ $mode != --verify ]]; then
    echo "$pool_info"
    printf '%q ' "${daemon[@]}"; echo
fi
if [[ $mode == --dry-run || ( $mode != --verify && ${DRY_RUN:-0} == 1 ) ]]; then exit 0; fi
[[ -x "$venv/bin/lmcache" ]] || { echo "Run bash setup_lmcache.sh first"; exit 1; }
export VIRTUAL_ENV="$venv" PATH="$venv/bin:$PATH" PYTHONNOUSERSITE=1
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
if [[ $nodes != off ]]; then
    command -v numactl >/dev/null || { echo "Install numactl or set LMCACHE_NUMA_NODES=off" >&2; exit 1; }
    "${numa[@]}" /bin/true || { echo "Cannot interleave on $nodes. Check numactl --hardware and container permissions." >&2; exit 1; }
fi
server_help=$("$venv/bin/lmcache" server --help)
[[ $server_help == *--l1-size-gb* ]] || { echo "Missing --l1-size-gb in LMCache CLI" >&2; exit 1; }
if [[ $allocator == non-lazy && $server_help != *--no-l1-use-lazy* ]]; then
    echo "This LMCache CLI does not advertise --no-l1-use-lazy. Aborting." >&2
    exit 1
fi
if [[ $mode == --verify ]]; then echo "Verified LMCache CLI"; exit 0; fi
ulimit -l unlimited
python3 - "$mp" "$http" "$budget_bytes" <<'PY'
import socket, sys
from pathlib import Path
for port in sys.argv[1:3]:
    try:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(('127.0.0.1', int(port)))
    except OSError as exc:
        sys.exit(f'Cannot bind port {port}: {exc}. Is LMCache already running?')
budget = int(sys.argv[3])
available = int(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')).split()[1])*1024
limit = Path('/sys/fs/cgroup/memory.max')
if limit.exists() and limit.read_text().strip().isdigit():
    available = min(available, int(limit.read_text()) - int(limit.with_name('memory.current').read_text()))
print('LMCache shared budget (bytes)', budget, 'available', available)
if available <= budget:
    sys.exit('Insufficient available memory. Stop the previous service first.')
PY
mkdir -p "$logdir"
echo "Log: $log"
echo "$pool_info" >>"$log"
if [[ $mode == --background ]]; then
    nohup "${daemon[@]}" </dev/null >>"$log" 2>&1 &
    pid=$!
    echo "LMCACHE_PID=$pid" | tee -a "$log"
    echo "Startup pending. Inspect: bash check_lmcache.sh  Stop after engine exits: bash stop_lmcache.sh"
else
    echo "LMCACHE_PID=$$" | tee -a "$log"
    exec "${daemon[@]}" > >(tee -a "$log") 2>&1
fi

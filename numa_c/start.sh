#!/usr/bin/env bash
# Launch only the experimental four-pool MP. No changes to the baseline environment.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:---foreground}
[[ $# -le 1 && $mode =~ ^--(foreground|background|dry-run)$ ]] || exit 2
args=(numa_c/mp.py --pool-gb "${NUMA_POOL_GB:-128}" --port "${LMCACHE_PORT:-5557}" --http-port "${LMCACHE_HTTP_PORT:-18083}")
if [[ $mode == --dry-run ]]; then exec python3 "${args[@]}" --dry-run; fi
export VIRTUAL_ENV=${LMCACHE_VENV:-/opt/sglang100-lmcache059-mp}
export PATH="$VIRTUAL_ENV/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
ulimit -l unlimited
py="$VIRTUAL_ENV/bin/python3"
[[ -x $py ]] || { echo "Missing LMCache Python: $py" >&2; exit 1; }
dir="results/numa_c/$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$dir"
echo "Results: $dir"
nvidia-smi topo -m > "$dir/topology.txt"
numastat -m > "$dir/before.txt"
git rev-parse HEAD > "$dir/commit.txt" || true
if [[ $mode == --background ]]; then
    nohup "$py" "${args[@]}" </dev/null > "$dir/mp.log" 2>&1 &
    pid=$!
    echo "$pid" > "$dir/pid"
    echo "Startup pending. PID=$pid  Log=$dir/mp.log"
else
    echo "$$" > "$dir/pid"
    exec "$py" "${args[@]}" > >(tee "$dir/mp.log") 2>&1
fi

#!/usr/bin/env bash
# Capture read-only evidence for one experimental MP, without clearing caches.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=${1:?Pass the results/numa_c/... directory printed by start.sh}
pid=$(cat "$dir/pid")
[[ $pid =~ ^[0-9]+$ ]] && grep -Fxqz 'numa_c/mp.py' "/proc/$pid/cmdline" || {
    echo "Experimental PID missing. Inspect $dir/mp.log" >&2; exit 1;
}
out="$dir/check_$(date +%Y%m%d_%H%M%S)_$$"
mkdir "$out"
numastat -p "$pid" | tee "$out/numastat.txt"
grep -E '^(GPU=|POOL |NUMA_C_READY |FIRST_ROUTE )' "$dir/mp.log" | tee "$out/placement.txt"
grep -q '^NUMA_C_READY ' "$out/placement.txt" || { echo "Pools not ready"; exit 1; }
python3 numa_c/status.py "$pid" "$out"

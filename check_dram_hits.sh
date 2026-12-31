#!/usr/bin/env bash
# 只读检查 HiCache 正式 DRAM 请求，按请求显示三层计数。默认查最近一次 GLM + HiCache。
set -euo pipefail
cd "$(dirname "$0")"
python3 - "$@" <<'PY'
import json
from pathlib import Path
import sys

if len(sys.argv) > 2:
    sys.exit("Usage: bash check_dram_hits.sh [result-directory-or-requests.jsonl]")
if len(sys.argv) == 2:
    path = Path(sys.argv[1])
    if path.is_dir():
        path /= "requests.jsonl"
else:
    path = max(Path("results/glm53/hicache").glob("*/requests.jsonl"), default=None)
if not path or not path.is_file():
    sys.exit("No requests.jsonl found. Pass the HiCache result directory.")
print("Reading", path)
config = path.with_name("config.json")
if config.exists():
    cfg = json.loads(config.read_text(encoding="utf-8"))
    if cfg.get("backend") == "lmcache" or cfg.get("lmcache_dram_only"):
        sys.exit("Expected HiCache. LMCache can remap storage to DRAM.")
total = bad = mixed = with_hbm = 0
with path.open(encoding="utf-8") as rows:
    for line in rows:
        r = json.loads(line)
        if r["source"] != "dram" or r["warmup"]:
            continue
        if "raw_storage" in r:
            sys.exit("Expected HiCache counters, found LMCache records.")
        d, h, s = r["hbm"], r["dram"], r["storage"]
        both = d > 0 and h > 0
        ok = (d == s == 0 and h == r["prefix_tokens"] == r["cached"] and h > 0
              and r["valid"])
        total += 1
        mixed += both
        with_hbm += d > 0
        bad += not ok
        print(f"rid={r.get('rid') or '-'} input={r['input_len']} C={r['concurrency']} "
              f"index={r['index']} expected={r['prefix_tokens']} req.cached_tokens_device={d} "
              f"req.cached_tokens_host={h} req.cached_tokens_storage={s} "
              f"mixed_hbm_dram={both} valid={ok}")
print(f"DRAM requests={total} with_hbm={with_hbm} mixed={mixed} invalid={bad}")
if not total or bad:
    sys.exit(1)
PY

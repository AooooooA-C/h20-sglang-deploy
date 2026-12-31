"""Natural HBM eviction test. No call to /flush_hbm_cache, even for preflight."""
import argparse
import asyncio
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Keep the original wire protocol, request timers, deterministic prompts and metrics.
import benchmark_prefix_cache as bench

MODELS = {"glm53": "GLM-5.3-Flash", "dsv41": "DeepSeek-V4.1-Flash"}


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("--allow-flush", action="store_true", required=True)
    p.add_argument("--quick", action="store_true", help="4K C1, one measured batch only")
    p.add_argument("--input-len", nargs="+", type=int, choices=[4096,32768,65536],
                   default=[4096,32768,65536])
    p.add_argument("--concurrency", nargs="+", type=int, choices=[1,8], default=[1,8])
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--warmup-batches", type=int, default=1)
    p.add_argument("--no-global-warmup", dest="global_warmup", action="store_false")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--server-log", type=Path)
    p.add_argument("--settle-s", type=float, default=1.0)
    a = p.parse_args(argv)
    if a.quick:
        a.input_len, a.concurrency = [4096], [1]
        a.repeat, a.warmup_batches, a.global_warmup = 1, 0, False
    if a.repeat < 1 or a.warmup_batches < 0 or not 0 <= a.settle_s <= 60:
        p.error("Check repeat, warmup and settle time")
    if len(set(a.input_len)) != len(a.input_len) or len(set(a.concurrency)) != len(a.concurrency):
        p.error("Duplicate test cases")
    if not a.server_log:
        logs = Path(os.getenv("PRESSURE_LOG_PATH") or ROOT/"logs/hicache_pressure")
        a.server_log = max(logs.glob(f"{a.model}_hicache_*.log"), key=lambda f:f.stat().st_mtime,
                           default=None)
    if not a.server_log or not a.server_log.is_file():
        p.error("Start the experimental service first or specify --server-log")
    return a


def capacity_plan(a, info, log):
    if (info.get("served_model_name") != MODELS[a.model] or info.get("tp_size") != 8
            or not info.get("enable_hierarchical_cache") or info.get("enable_lmcache")
            or info.get("hicache_write_policy") != "write_through"
            or info.get("hicache_storage_backend")):
        raise ValueError("Expected matching TP8 HiCache write_through service without L3")
    page = int(info["page_size"])
    cap = int(info["max_total_num_tokens"])
    limit = int(info["max_req_input_len"])
    if page <= 0 or cap <= page or limit <= page:
        raise ValueError("Invalid capacity metadata")
    length = min(65536, limit-1, cap-page) // page * page
    if not length:
        raise ValueError("GPU token budget too small for one pressure page plus output")
    count = math.ceil(cap/length) + 1
    if max(a.input_len) >= limit or max(a.concurrency) > int(info["max_running_requests"]):
        raise ValueError("Context or concurrency exceeds running server limits")
    live = (math.ceil(max(a.input_len)/page)+1)*page*max(a.concurrency)
    if live > cap:
        raise ValueError(f"Need at least {live} device tokens including output pages, have {cap}")
    lines = [line for line in log.splitlines() if re.search(r'\bTP0\b', line)]
    if a.model == "glm53":
        pattern = r"hierarchical KV host pool:\s*([\d,]+) tokens"
    else:
        pattern = r"V4 paged pool 'deepseek_v4_c1' .*?pages=(\d+)"
    values = [int(m.group(1).replace(",", "")) for line in lines
              if (m := re.search(pattern, line, re.I))]
    if len(values) != 1:
        raise ValueError("Need one TP0 host pool allocation in this launch log. Check --server-log.")
    host = values[0] * (page if a.model == "dsv41" else 1)
    if a.model == "dsv41":
        if abs(host - cap * float(info["hicache_ratio"])) > 2 * page * float(info["hicache_ratio"]):
            raise ValueError("C1 pages disagree with device capacity and ratio. Check server log.")
    required = live + count*(length+page)
    if host < max(3*cap, required):
        raise ValueError(f"FULL host pool {host} below experiment budget {max(3*cap, required)}. "
                         "Increase host pool or reduce device capacity and/or concurrency.")
    return dict(page=page, device_tokens=cap, host_full_tokens=host, host_ratio=host/cap,
                pressure_len=length, pressure_count=count, required_host_tokens=required)


def write_json(file, data):
    file.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


async def cold(session, ids, phase, record, trace):
    meta = await bench.request(session, bench.payload(ids, False), len(ids), False)
    trace.write(json.dumps(dict(**record, phase=phase, rid=meta.get("id"), tokens=len(ids),
                                cached=meta.get("cached_tokens"))) + "\n")
    if meta.get("cached_tokens") != 0:
        raise RuntimeError(f"{phase} was not cold. Check cache reset or prefix collision.")


async def scenario(session, a, plan, spec, raw, trace, *, global_phase=False):
    n, c, _, _, groups = spec
    prefixes = bench.make_prefixes(a, spec)
    measured, elapsed, evict_s, prime_s = [], 0., 0., 0.
    warm = 0 if global_phase else a.warmup_batches
    for i in range(-warm*c, len(groups), c):
        chosen = groups[:c] if i < 0 else groups[i:i+c]
        record = dict(input_len=n, concurrency=c, batch=i//c, warmup=global_phase or i<0)
        print(f"input={n} C={c} batch={i//c} warmup={record['warmup']}", flush=True)
        await bench.clear_tiers(session, False)
        try:
            start = time.perf_counter()
            await asyncio.gather(*(cold(session, prefixes[g], "prime", record, trace)
                                   for g in chosen))
            prime_s += time.perf_counter()-start
            start = time.perf_counter()
            await asyncio.sleep(a.settle_s)
            for j in range(plan["pressure_count"]):
                ids = bench.tokens(f"{a.seed}/pressure/{j}", plan["pressure_len"], 14500+j)
                print(f"  pressure {j+1}/{plan['pressure_count']}", flush=True)
                await cold(session, ids, "pressure", record, trace)
            await asyncio.sleep(a.settle_s)
            evict_s += time.perf_counter()-start
            bodies = []
            for j, g in enumerate(chosen, i):
                suffix = bench.tokens(f"{a.seed}/{n}/dram/{j}", n-g[0], 2*(j+warm*c)+1)
                bodies.append(bench.payload(prefixes[g]+suffix, True))
            start = time.perf_counter()
            batch = await asyncio.gather(*(bench.request(session, b, n, True, True) for b in bodies))
            seconds = time.perf_counter()-start
            for j, ((k, slot), row) in enumerate(zip(chosen, batch), i):
                valid = (row["hbm"], row["dram"], row["storage"], row["cached"]) == (0,k,0,k)
                row.update(**record, source="dram", target_ratio=.9, index=j, prefix_tokens=k,
                           prefix_group=f"{k}/{slot}", miss=n-row["cached"], valid=valid,
                           batch_size=c, batch_s=seconds)
                raw.write(json.dumps(row)+"\n")
                print(f"  target rid={row['rid']} expected={k} HBM={row['hbm']} "
                      f"DRAM={row['dram']} storage={row['storage']} valid={valid}")
            if not all(row["valid"] for row in batch):
                raise RuntimeError("Invalid DRAM source or token count. See requests.jsonl / global_warmup.jsonl")
            if not record["warmup"]:
                measured.extend(batch)
                elapsed += seconds
        finally:
            await bench.clear_tiers(session, False)
    if global_phase:
        return
    result = bench.summarize(spec, measured, elapsed)
    bench.add_timing_summary(result, measured)
    result.update(backend="hicache", dram_eviction="pressure", priming_strategy="per_batch",
                  reused_hbm_plan=False, evict_s=evict_s, prime_s=prime_s,
                  pressure_requests_per_batch=plan["pressure_count"],
                  pressure_tokens_per_batch=plan["pressure_count"]*plan["pressure_len"])
    return result


async def run(a, url, output):
    async with aiohttp.ClientSession(base_url=url, connector=aiohttp.TCPConnector(force_close=True),
                                     timeout=aiohttp.ClientTimeout(total=1200)) as session:
        async with session.get("/server_info", allow_redirects=False) as resp:
            resp.raise_for_status()
            info = await resp.json()
        log = a.server_log.read_text(encoding="utf-8", errors="replace")
        plan = capacity_plan(a, info, log)
        print("Capacity:", plan)
        a.align = plan["page"]
        specs = [(n,c,"dram",.9,bench.prefix_plan(n,c,.9,a.repeat*c,a.align))
                 for n in a.input_len for c in a.concurrency]
        stages = bench.global_plan(a, specs)
        out = output/a.model/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True)
        print("Results:", out)
        fields = ("served_model_name","tp_size","page_size","max_total_num_tokens","max_running_requests",
                  "version","attention_backend","moe_runner_backend","context_length","hicache_io_backend",
                  "cuda_graph_max_bs_decode","cuda_graph_backend_prefill","mamba_radix_cache_strategy",
                  "hicache_size","hicache_ratio","hicache_write_policy","hicache_mem_layout",
                  "mem_fraction_static","chunked_prefill_size","ep_size","mamba_track_interval")
        write_json(out/"config.json", dict(vars(a), backend="hicache", capacity=plan, dram_eviction="pressure",
                   server={k:info.get(k) for k in fields}))
        with (out/"pressure.jsonl").open("w", buffering=1) as trace, \
             (out/"global_warmup.jsonl").open("w", buffering=1) as warm, \
             (out/"requests.jsonl").open("w", buffering=1) as raw:
            warm_args = argparse.Namespace(**vars(a))
            warm_args.seed = f"{a.seed}/global"
            for spec in stages:
                await scenario(session, warm_args, plan, spec, warm, trace, global_phase=True)
            for index, spec in enumerate(specs, 1):
                result = await scenario(session, a, plan, spec, raw, trace)
                with (out/"summary.csv").open("a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(result))
                    if index == 1:
                        writer.writeheader()
                    writer.writerow(result)
                print(f"[{index}/{len(specs)}] TTFT={result['ttft_mean_ms']:.2f} ms "
                      f"input={result['input_tok_s']:.1f} tok/s DRAM={result['dram_ratio']:.2%}")
        print(f"Completed {len(specs)}/{len(specs)}", out)
        return out


if __name__ == "__main__":
    host = os.getenv("HOST") or "127.0.0.1"
    if host == "0.0.0.0":
        host = "127.0.0.1"
    port = int(os.getenv("PORT") or 10010)
    asyncio.run(run(options(), f"http://{host}:{port}", ROOT/"results/hicache_pressure"))

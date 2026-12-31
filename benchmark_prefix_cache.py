"""Paired SGLang HiCache / DRAM-only LMCache benchmark on an isolated instance."""
import secrets
import argparse
import asyncio
import csv
import json
import math
import os
import random
import statistics
import time
from collections import Counter
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp

SERVER_TIMES = {"server_ttft": "first_token_latency",
                "prefill_latency": "prefill_latency", "queue_time": "queue_time"}


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", required=True, help="Trusted server root, without /v1")
    p.add_argument("--input-len", nargs="+", type=int, default=[4096, 32768, 65536])
    p.add_argument("--output-len", type=int, choices=[1], default=1)
    p.add_argument("--concurrency", nargs="+", type=int, default=[1, 8])
    p.add_argument("--cache-source", nargs="+", choices=["cold", "hbm", "dram"],
                   default=["cold", "hbm", "dram"])
    p.add_argument("--hit-ratio", type=float, nargs="+", help="0 selects cold, positive ratios select hbm/dram")
    p.add_argument("--align", type=int, help="Prefix alignment, defaults to server page_size")
    count = p.add_mutually_exclusive_group()
    count.add_argument("--repeat", type=int, help="Measured batches per case (default: 5)")
    count.add_argument("--num-prompts", type=int, help="Fixed measured requests per case instead of --repeat")
    p.add_argument("--warmup-batches", type=int, default=1)
    p.add_argument("--no-global-warmup", dest="global_warmup", action="store_false",
                   help="Skip the initial warmup suite; --warmup-batches controls per-case warmup")
    p.add_argument("--keep-alive", action="store_true",
                   help="Reuse HTTP connections for comparison (default: new connection per request)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--server-timing", action="store_true", help="Also record SGLang timing metadata")
    p.add_argument("--dram-eviction", choices=["pressure", "flush"],
                   help="Isolated HiCache DRAM test with fresh prefixes before every batch")
    p.add_argument("--lmcache-dram-only", action="store_true",
                   help="Confirm the LMCache daemon has only local DRAM storage")
    p.add_argument("--output-dir", type=Path, help="Override automatic model/backend results directory")
    p.add_argument("--allow-flush", action="store_true", help="Allow instance-wide cache resets")
    a = p.parse_args(argv)
    a.base_url = a.base_url.rstrip("/")
    url = urlsplit(a.base_url)
    if (url.scheme not in ("https", "http") or not url.hostname or url.username is not None
            or url.path or url.query or url.fragment):
        p.error("Expected http(s)://host:port")
    if a.num_prompts is None and a.repeat is None:
        a.repeat = 5
    samples = a.repeat if a.repeat is not None else a.num_prompts
    if min(*a.input_len, *a.concurrency, samples) <= 0 or a.warmup_batches < 0:
        p.error("Lengths, concurrency and sample count must be positive")
    if a.num_prompts is not None and a.num_prompts < max(a.concurrency):
        p.error("--num-prompts must cover at least one full batch per concurrency")
    if a.hit_ratio is None:
        a.hit_ratio = ([0] if "cold" in a.cache_source else []) + ([.9] if set(a.cache_source)-{"cold"} else [])
    if any(not 0 <= r < 1 for r in a.hit_ratio):
        p.error("Expected 0 <= hit ratio < 1")
    if a.dram_eviction and (a.cache_source != ["dram"] or a.lmcache_dram_only
                            or not all(a.hit_ratio)):
        p.error("--dram-eviction requires HiCache, --cache-source dram and positive hit ratios")
    if not a.allow_flush:
        p.error("Dedicated server required: --allow-flush resets instance-wide caches")
    return a


def prefix_plan(n, c, ratio, count, align):
    """Round once per measured case, then distribute whole pages cumulatively."""
    if not ratio:
        return [(0, 0)] * count
    # Reserve a non-shared suffix; never mix zero-hit rows into a hit case.
    cap = (n - 1) // align
    if cap < 1:
        raise ValueError("Input must fit a cached page and a unique suffix")
    target = Fraction(str(ratio)) * n * count / align
    units = math.floor(target + Fraction(1, 2))
    if not count <= units <= cap * count:
        raise ValueError(f"Target {ratio} is not reachable with {n} tokens and alignment {align}")
    # Each distinct length gets its own primed states. Never rely on a longer
    # Mamba prefix also being reusable at an intermediate checkpoint.
    plan, previous = [], 0
    slots = Counter()
    for j in range(count):
        if j % c == 0:
            slots.clear()
        total = ((j+1)*units + count//2) // count
        length = (total-previous)*align
        plan.append((length, slots[length]))
        slots[length] += 1
        previous = total
    return plan


def cases(a):
    for n in a.input_len:
        for c in a.concurrency:
            for r in a.hit_ratio:
                count = a.num_prompts or a.repeat*c
                plan = prefix_plan(n, c, r, count, a.align)
                sources = ["cold"] if not r else [s for s in ("hbm", "dram") if s in a.cache_source]
                if not sources:
                    raise ValueError("Positive hit ratio requires hbm or dram")
                for source in sources:
                    yield n, c, source, r, plan


def tokens(seed, length, serial):
    """Give every branch a unique leading token sequence, including warmups."""
    ids = random.Random(seed).choices(range(1000, 30000), k=length)
    for i in range(length):
        serial, digit = divmod(serial, 14500)
        ids[i] = 1000 + digit + (14500 if serial else 0)
        if not serial:
            return ids
    raise ValueError("Too few suffix tokens for unique request IDs")


def make_prefixes(a, spec):
    n, c, _, r, plan = spec
    groups = sorted(set(plan)) if r else []
    return {group: tokens(f"{a.seed}/{n}/{c}/{r}/{group}", group[0], idx)
            for idx, group in enumerate(groups)}


async def prime(session, prefixes, c):
    groups = list(prefixes.values())
    for i in range(0, len(groups), c):
        await asyncio.gather(*(request(session, payload(ids, False), len(ids), False)
                               for ids in groups[i:i+c]))


def payload(ids, stream):
    return json.dumps({"input_ids": ids, "stream": stream,
                       "sampling_params": {"temperature": 0, "max_new_tokens": 1,
                                           "ignore_eos": True}}, separators=(",", ":")).encode()


def check_count(m, n):
    if m["prompt_tokens"] != n or m["completion_tokens"] != 1:
        raise ValueError(f"Expected {n} input tokens and one output token")
    finish = m.get("finish_reason")
    if isinstance(finish, dict) and finish.get("type") == "abort":
        raise ValueError("Server aborted request")


def milliseconds(value):
    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
        return value * 1000
    return None


async def request(session, body, n, stream, server_timing=False):
    start = time.perf_counter()
    async with session.post("/generate", data=body, headers={"Content-Type": "application/json"},
                            allow_redirects=False) as resp:
        if resp.status != 200:
            raise RuntimeError(f"/generate HTTP {resp.status}: {(await resp.text())[:300]}")
        if not stream:
            meta = (await resp.json())["meta_info"]
            check_count(meta, n)
            return meta
        first = meta = None
        timing = {}
        async for line in resp.content:
            received = time.perf_counter()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(str(event["error"])[:300])
            m = event.get("meta_info", {})
            if server_timing:
                for name, field in SERVER_TIMES.items():
                    value = milliseconds(m.get(field))
                    if value is not None:
                        timing[name + "_ms"] = value
            if m.get("completion_tokens", 0) > 0:
                if first is None:
                    first = received
                meta = m
        else:
            raise RuntimeError("Truncated /generate stream")
        if first is None:
            raise RuntimeError("No output token in stream")
        check_count(meta, n)
        d = meta.get("cached_tokens_details") or {}
        if meta["cached_tokens"] and not {"device", "host"} <= d.keys():
            raise RuntimeError("Missing device/host counts. Cannot verify the cache source.")
        if server_timing:
            timing["client_ttft_ms"] = (first-start)*1000
            for name in SERVER_TIMES:
                timing.setdefault(name + "_ms", None)
        return dict(ttft_ms=(first-start)*1000, cached=meta["cached_tokens"], rid=meta.get("id"), **timing,
                    hbm=d.get("device", 0), dram=d.get("host", 0), storage=d.get("storage", 0))


async def reset(session, hbm_only, *, expect_empty=False):
    path = "/flush_hbm_cache" if hbm_only else "/flush_cache?timeout=60"
    key = os.getenv("SGLANG_ADMIN_API_KEY")
    headers = {"Authorization": "Bearer " + key} if key else {}
    deadline = time.monotonic() + 60
    while True:
        async with session.post(path, headers=headers, allow_redirects=False) as resp:
            text = await resp.text()
            if resp.status in (401, 403):
                raise RuntimeError(
                    f"{path} HTTP {resp.status}: 管理接口拒绝了请求。请检查服务端和压测端的 "
                    "SGLANG_ADMIN_API_KEY 是否一致。若旧服务继承了不需要的密钥，"
                    "请在干净的终端中重启服务。"
                )
            if hbm_only and resp.status == 404:
                raise RuntimeError("Missing /flush_hbm_cache. Stop the server, run bash patch_hbm.sh and restart.")
            if resp.status == 200:
                if hbm_only:
                    report = json.loads(text)
                    expected = "empty" if expect_empty else "evicted"
                    if report.get("reason") != expected or report.get("unbacked_tokens") != 0:
                        raise RuntimeError("HBM eviction unconfirmed: " + text[:600])
                elif not text.startswith("Cache flushed."):
                    raise RuntimeError("Unexpected /flush_cache response")
                return
            if not (hbm_only and resp.status == 409 and time.monotonic() < deadline
                    and json.loads(text).get("reason") in ("busy", "protected")):
                raise RuntimeError(f"{path} HTTP {resp.status}: {text[:600]}")
        await asyncio.sleep(.5)


async def clear_tiers(session, lmcache):
    await reset(session, False)
    if lmcache:
        # /flush_cache resets SGLang's local tree but not the standalone MP daemon.
        path = "/hicache/storage-backend/clear"
        key = os.getenv("SGLANG_ADMIN_API_KEY")
        headers = {"Authorization": "Bearer " + key} if key else {}
        async with session.post(path, headers=headers, allow_redirects=False) as resp:
            body = await resp.text()
            if resp.status != 200 or not body.startswith("Hierarchical cache storage backend cleared."):
                raise RuntimeError(f"{path} HTTP {resp.status}: {body[:300]}")


def percentile(values, p):
    x = (len(values)-1) * p
    lo = int(x)
    return values[lo] + (values[math.ceil(x)]-values[lo]) * (x-lo)


def add_timing_summary(result, rows):
    result["total_tok_s"] = result["input_tok_s"] + result["output_tok_s"]
    for name in ("client_ttft", *SERVER_TIMES):
        values = sorted(v for row in rows if (v := row[name + "_ms"]) is not None)
        result[name + "_count"] = len(values)
        if len(values) != len(rows):
            print(f"WARNING: {name} available for {len(values)}/{len(rows)} requests. "
                  "Check --enable-metrics and /generate meta_info.", flush=True)
        result[name + "_mean_ms"] = statistics.mean(values) if values else None
        result[name + "_std_ms"] = statistics.pstdev(values) if values else None
        for p in (50, 90, 95, 99):
            result[f"{name}_p{p}_ms"] = percentile(values, p/100) if values else None
    print("  Mean (ms):", " ".join(
        f"{key[:-8]}={value:.3f}" if value is not None else f"{key[:-8]}=N/A"
        for key, value in result.items() if key.endswith("_mean_ms") and key != "ttft_mean_ms"))


def summarize(spec, rows, elapsed):
    n, c, source, r, plan = spec
    lengths = [k for k, _ in plan]
    times = sorted(row["ttft_ms"] for row in rows)
    rate = len(rows)/elapsed
    return dict(input_len=n, concurrency=c, source=source, target_ratio=r,
                prefix_tokens=statistics.mean(lengths), prefix_min=min(lengths), prefix_max=max(lengths),
                planned_ratio=sum(lengths)/(n*len(rows)), batches=math.ceil(len(rows)/c),
                requests=len(rows), last_batch=len(rows) % c or c, measured_s=elapsed,
                **{name+"_ratio": sum(row[name] for row in rows)/(n*len(rows))
                   for name in ("hbm", "dram", "storage", "miss")},
                ttft_mean_ms=statistics.mean(times),
                **{f"ttft_p{p}_ms": percentile(times, p/100) for p in [50, 90, 99]},
                req_s=rate, input_tok_s=n*rate, output_tok_s=rate,
                uncached_input_tok_s=sum(row["miss"] for row in rows)/elapsed)


def priming_policy(spec, warmups, capacity, page):
    """Budget unique prefixes, retained input pages and one live output batch."""
    n, c, source, _, groups = spec
    if source == "cold":
        return "none", 0
    prefix_tokens = sum(k for k, _ in set(groups))
    # Priming may itself need an extra page per concurrent request.
    need = prefix_tokens + c * page
    if source == "hbm":
        padded = ((n + page - 1) // page) * page
        need += sum(padded - k for k, _ in groups)
        need += warmups * sum(padded - k for k, _ in groups[:c])
    # DRAM evicts device pages before every wave, so suffixes do not accumulate.
    return ("per_batch" if need > capacity else "shared"), need


def eviction_policy(a, spec, warmups, capacity, page):
    strategy, need = priming_policy(spec, warmups, capacity, page)
    return ("per_batch" if a.dram_eviction else strategy), need


async def pressure_evict(session, a):
    # Each wave begins with a full reset before priming. Pressure uses disjoint
    # leading tokens from all target prefixes and never touches the flush endpoint.
    n = a.pressure_length
    for j in range(a.pressure_count):
        ids = tokens(f"{a.seed}/pressure/{j}", n, 14500 + j)
        print(f"  HBM pressure {j+1}/{a.pressure_count} input={n}", flush=True)
        meta = await request(session, payload(ids, False), n, False)
        if meta.get("cached_tokens") != 0:
            raise RuntimeError(f"Cannot confirm cold eviction pressure at request {j+1}")


async def measure(session, a, spec, raw, prefixes, strategy, reuse, *, global_phase=False):
    n, c, source, r, plan = spec
    count = len(plan)
    planned = sum(k for k, _ in plan)/(n*count)
    print(f"input={n} C={c} {source} requests={count} target={r:.2%} aligned={planned:.4%}", flush=True)
    rows, elapsed, evict_s = [], 0., 0.
    prime_s, primed_groups, reset_s = 0., 0, 0.
    async def prepare(selected):
        nonlocal prime_s, primed_groups
        started = time.perf_counter()
        await prime(session, selected, c)
        prime_s += time.perf_counter() - started
        primed_groups += len(selected)

    if strategy == "shared" and not reuse:
        await prepare(prefixes)
    for i in range(-a.warmup_batches*c, count, c):
        # Warmups reuse the first full batch's plan but not its suffixes.
        groups = plan[:c] if i < 0 else plan[i:i+c]
        if strategy == "per_batch":
            # First wave already has a clean server from the preceding boundary.
            if i != -a.warmup_batches*c:
                started = time.perf_counter()
                await clear_tiers(session, a.lmcache_dram_only)
                reset_s += time.perf_counter() - started
            await prepare({group: prefixes[group] for group in groups})
        bodies = []
        for j, group in enumerate(groups, i):
            serial = 2*(j+a.warmup_batches*c) + int(source == "dram")
            seed = f"{a.seed}/{c}" if a.lmcache_dram_only else a.seed
            suffix = tokens(f"{seed}/{n}/{source}/{j}", n-group[0], serial)
            bodies.append(payload(prefixes.get(group, []) + suffix, True))
        if source == "dram":
            evict_start = time.perf_counter()
            if a.dram_eviction == "pressure":
                await pressure_evict(session, a)
            else:
                await reset(session, not a.lmcache_dram_only)
            evict_s += time.perf_counter() - evict_start
        start = time.perf_counter()
        batch = await asyncio.gather(*(request(session, b, n, True, a.server_timing) for b in bodies))
        seconds = time.perf_counter()-start
        bad = []
        for j, ((k, slot), row) in enumerate(zip(groups, batch), i):
            if a.lmcache_dram_only:
                # MP loads are attributed to storage by SGLang. Preserve raw counters.
                row.update(raw_host=row["dram"], raw_storage=row["storage"])
                if row["storage"] and not row["dram"]:
                    row["dram"], row["storage"] = row["storage"], 0
            expected = (k if source == "hbm" else 0, k if source == "dram" else 0, 0)
            actual = (row["hbm"], row["dram"], row["storage"])
            row.update(miss=n-row["cached"], valid=actual == expected and row["cached"] == k)
            if a.dram_eviction:
                print(f"  [DRAM target] rid={row['rid']} warmup={global_phase or i < 0} "
                      f"index={j} expected={k} req.cached_tokens_device={row['hbm']} "
                      f"req.cached_tokens_host={row['dram']} req.cached_tokens_storage={row['storage']} "
                      f"mixed_hbm_dram={row['hbm'] > 0 and row['dram'] > 0} valid={row['valid']}",
                      flush=True)
            raw.write(json.dumps(dict(input_len=n, concurrency=c, source=source, target_ratio=r,
                                      prefix_tokens=k, prefix_group=f"{k}/{slot}" if k else None,
                                      index=j, warmup=global_phase or i < 0, batch_size=len(groups),
                                      batch_s=seconds, **row))+"\n")
            if not row["valid"]:
                bad.append((j, expected, actual, row["cached"]))
        raw.flush()
        if bad:
            raise RuntimeError(f"Expected (HBM, DRAM, storage) mismatch: (index, expected, actual, cached)={bad}")
        if i >= 0:
            elapsed += seconds
            rows.extend(batch)
            if len(rows) % (10*c) == 0:
                print(f"  {len(rows)}/{count}", flush=True)
    result = summarize(spec, rows, elapsed)
    if a.server_timing:
        add_timing_summary(result, rows)
    result.update(evict_s=evict_s, prime_s=prime_s, primed_groups=primed_groups,
                  batch_reset_s=reset_s, priming_strategy=strategy, reused_hbm_plan=reuse)
    if a.dram_eviction:
        result.update(dram_eviction=a.dram_eviction, pressure_requests_per_batch=a.pressure_count,
                      pressure_tokens_per_batch=a.pressure_count * a.pressure_length)
    return result


def global_plan(a, plan):
    if not a.global_warmup:
        return []
    # Never introduce an unrequested input size, concurrency or cache source.
    selected = {(n, c, source, r) for n, c, source, r, _ in plan}
    stages = [(n, c, "cold", 0, 1) for n in (4096, 32768) for c in (1, 8)]
    stages += [(4096, 1, source, .9, 2) for source in ("hbm", "dram")]
    return [(n, c, source, r, prefix_plan(n, c, r, c*batches, a.align))
            for n, c, source, r, batches in stages if (n, c, source, r) in selected]


async def warm_up(session, a, stages, out, capacity, page):
    warm = argparse.Namespace(**vars(a))
    warm.seed = f"{a.seed}/global"
    warm.warmup_batches = 0
    started = time.perf_counter()
    with (out / "global_warmup.jsonl").open("w", encoding="utf-8") as raw:
        for index, spec in enumerate(stages, 1):
            print(f"[Global warmup {index}/{len(stages)}]", flush=True)
            strategy, _ = eviction_policy(a, spec, 0, capacity, page)
            try:
                await measure(session, warm, spec, raw, make_prefixes(warm, spec),
                              strategy, False, global_phase=True)
            finally:
                await clear_tiers(session, a.lmcache_dram_only)
    print(f"Global warmup complete in {time.perf_counter()-started:.2f}s. Caches reset.", flush=True)


def result_root(a, info):
    if a.output_dir is not None:
        return a.output_dir
    tag = {"GLM-5.3-Flash": "glm53", "DeepSeek-V4.1-Flash": "dsv41"}.get(info.get("served_model_name"))
    if getattr(a, "dram_eviction", None):
        return Path("results") / (tag or "unknown") / "hicache_dram" / a.dram_eviction
    return Path("results") / tag / a.backend if tag else Path("results")


async def run(a):
    started = time.perf_counter()
    print("HTTP Keep-Alive:", "enabled" if a.keep_alive else "disabled")
    connector = aiohttp.TCPConnector(limit=max(a.concurrency), force_close=not a.keep_alive)
    async with aiohttp.ClientSession(base_url=a.base_url, timeout=aiohttp.ClientTimeout(total=1200),
                                     connector=connector) as session:
        async with session.get("/server_info", allow_redirects=False) as resp:
            resp.raise_for_status()
            info = await resp.json()
        lmcache = bool(info.get("enable_lmcache"))
        if lmcache == bool(info.get("enable_hierarchical_cache")):
            raise ValueError("Enable exactly one of HiCache and LMCache")
        if lmcache != a.lmcache_dram_only:
            raise ValueError("Use --lmcache-dram-only only for LMCache with local DRAM and no other storage")
        if lmcache:
            # Also isolate runs in case an MP clear was acknowledged but not applied.
            a.seed = f"{a.seed}/{secrets.token_hex(16)}"
        a.backend = "lmcache" if lmcache else "hicache"
        print("Cache backend:", a.backend)
        if a.server_timing and info.get("enable_metrics") is False:
            raise ValueError("Restart SGLang with --enable-metrics to collect server timing")
        page = int(info.get("page_size") or 0)
        if a.align is None:
            a.align = page
        if a.align <= 0 or (page > 0 and a.align % page):
            raise ValueError(f"Choose a positive --align compatible with server page_size={page}")
        plan = list(cases(a))
        stages = global_plan(a, plan)
        for n, c, source, _, groups in plan:
            if n >= int(info["max_req_input_len"]) or (n+a.output_len)*c > int(info["max_total_num_tokens"]):
                raise ValueError(f"Insufficient context or GPU tokens for {n} x {c}. Check server limits.")
            if info.get("max_running_requests") and c > int(info["max_running_requests"]):
                raise ValueError(f"Increase server --max-running-requests to at least {c}")
        if a.dram_eviction:
            a.pressure_count = a.pressure_length = 0
            if info.get("hicache_write_policy", "write_through") != "write_through":
                raise ValueError("DRAM eviction comparison requires HiCache write_through")
            if a.dram_eviction == "pressure":
                capacity = int(info["max_total_num_tokens"])
                unit = page or a.align
                limit = min(65536, int(info["max_req_input_len"])-1, capacity-unit)
                a.pressure_length = limit // unit * unit
                if a.pressure_length < unit:
                    raise ValueError("Insufficient capacity for eviction pressure")
                a.pressure_count = math.ceil(capacity / a.pressure_length) + 1
            print(f"DRAM eviction={a.dram_eviction} pressure per batch="
                  f"{a.pressure_count} x {a.pressure_length} tokens", flush=True)
        policies = [eviction_policy(a, spec, a.warmup_batches, int(info["max_total_num_tokens"]),
                                   page or a.align) for spec in plan]
        # Use the first case's reset to verify access before writing any results.
        await clear_tiers(session, lmcache)
        if not lmcache and a.dram_eviction != "pressure" and any(spec[2] == "dram" for spec in plan):
            await reset(session, True, expect_empty=True)
        out = result_root(a, info) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True)
        print("Results:", out, flush=True)
        config = {key: val for key, val in vars(a).items() if key not in ("base_url", "output_dir")}
        config["workload"] = "capacity_aware_v2"
        config["global_warmup_plan"] = [
            dict(input_len=n, concurrency=c, source=s, target_ratio=r, batches=len(g)//c)
            for n, c, s, r, g in stages]
        config["server"] = {key: info.get(key) for key in ("served_model_name", "version", "tp_size",
                            "max_running_requests", "max_total_num_tokens", "max_req_input_len", "page_size",
                            "ep_size", "moe_runner_backend", "hicache_ratio", "attention_backend",
                            "mem_fraction_static", "context_length", "chunked_prefill_size",
                            "cuda_graph_max_bs_decode", "cuda_graph_backend_prefill",
                            "hicache_size", "hicache_write_policy", "hicache_io_backend", "hicache_mem_layout",
                            "mamba_radix_cache_strategy", "mamba_track_interval")}
        (out/"config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        if stages:
            await warm_up(session, a, stages, out, int(info["max_total_num_tokens"]), page or a.align)
        results, previous, prefixes = [], None, {}
        with (out/"requests.jsonl").open("w", encoding="utf-8") as raw, \
             (out/"summary.csv").open("w", newline="", encoding="utf-8") as csvfile:
            for index, spec in enumerate(plan, 1):
                n, c, source, r, groups = spec
                strategy, estimate = policies[index-1]
                reuse = source == "dram" and previous == (n, c, "hbm", r)
                keep_prefixes = False
                try:
                    print(f"[{index}/{len(plan)}] {source} priming={strategy} "
                          f"shared_budget={estimate} capacity={info['max_total_num_tokens']}", flush=True)
                    if not reuse:
                        prefixes = make_prefixes(a, spec)
                    result = await measure(session, a, spec, raw, prefixes, strategy, reuse)
                    result.update(backend=a.backend, shared_budget_tokens=estimate)
                    if not results:
                        writer = csv.DictWriter(csvfile, fieldnames=list(result))
                        writer.writeheader()
                    results.append(result)
                    writer.writerow(result)
                    csvfile.flush()
                    (out/"summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
                    print("  mean={ttft_mean_ms:.2f} ms P50={ttft_p50_ms:.2f} ms "
                          "{req_s:.3f} req/s {input_tok_s:.1f} input tok/s "
                          "HBM={hbm_ratio:.2%} DRAM={dram_ratio:.2%}".format(**result), flush=True)
                    # Per-batch HBM contains only the last wave's prefixes.
                    keep_prefixes = (source == "hbm" and strategy == "shared" and index < len(plan)
                                     and plan[index][:4] == (n, c, "dram", r))
                    previous = spec[:4] if keep_prefixes else None
                finally:
                    if not keep_prefixes:
                        await clear_tiers(session, lmcache)
                        prefixes.clear()
                        print(f"  Reset after input={n} C={c} {source}: SGLang cache cleared"
                              + (", LMCache clear acknowledged" if lmcache else ""), flush=True)
        print(f"Completed {len(results)}/{len(plan)} in {time.perf_counter()-started:.1f}s  {out/'summary.csv'}", flush=True)
        return results


if __name__ == "__main__":
    try:
        asyncio.run(run(options()))
    except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError, ValueError, KeyError) as exc:
        raise SystemExit(f"Benchmark stopped: {type(exc).__name__}: {exc}") from exc

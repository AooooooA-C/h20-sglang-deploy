"""Paired SGLang HiCache benchmark. Use only on an isolated test instance."""
import argparse
import asyncio
import csv
import json
import math
import os
import random
import statistics
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp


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
    p.add_argument("--num-prompts", type=int, default=104, help="Measured requests per case")
    p.add_argument("--warmup-batches", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    p.add_argument("--allow-flush", action="store_true", help="Allow instance-wide cache resets")
    a = p.parse_args(argv)
    a.base_url = a.base_url.rstrip("/")
    url = urlsplit(a.base_url)
    if (url.scheme not in ("https", "http") or not url.hostname or url.username is not None
            or url.path or url.query or url.fragment):
        p.error("Expected http(s)://host:port")
    if min(*a.input_len, *a.concurrency, a.num_prompts) <= 0 or a.warmup_batches < 0:
        p.error("Lengths, concurrency, alignment and sample count must be positive")
    if a.num_prompts < max(a.concurrency):
        p.error("--num-prompts must cover at least one full batch per concurrency")
    if a.hit_ratio is None:
        a.hit_ratio = ([0] if "cold" in a.cache_source else []) + ([.9] if set(a.cache_source)-{"cold"} else [])
    if any(not 0 <= r < 1 for r in a.hit_ratio):
        p.error("Expected 0 <= hit ratio < 1")
    if not a.allow_flush:
        p.error("Dedicated server required: --allow-flush resets both HBM and DRAM before each case")
    return a


def cases(a):
    for n in a.input_len:
        for c in a.concurrency:
            for r in a.hit_ratio:
                k = int(n * r) // a.align * a.align
                if r and not k:
                    raise ValueError("Aligned prefix is empty. Check --align and --hit-ratio")
                sources = ["cold"] if not r else [s for s in a.cache_source if s != "cold"]
                if not sources:
                    raise ValueError("Positive hit ratio requires hbm or dram")
                for source in sources:
                    yield n, c, source, r, k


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


async def request(session, body, n, stream):
    start = time.perf_counter()
    async with session.post("/generate", data=body, headers={"Content-Type": "application/json"},
                            allow_redirects=False) as resp:
        if resp.status != 200:
            raise RuntimeError(f"/generate HTTP {resp.status}: {(await resp.text())[:300]}")
        if not stream:
            check_count((await resp.json())["meta_info"], n)
            return
        first = meta = None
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
        return dict(ttft_ms=(first-start)*1000, cached=meta["cached_tokens"],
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


def percentile(values, p):
    x = (len(values)-1) * p
    lo = int(x)
    return values[lo] + (values[math.ceil(x)]-values[lo]) * (x-lo)


def summarize(spec, rows, elapsed):
    n, c, source, r, k = spec
    times = sorted(row["ttft_ms"] for row in rows)
    rate = len(rows)/elapsed
    return dict(input_len=n, concurrency=c, source=source, target_ratio=r, prefix_tokens=k,
                requests=len(rows), last_batch=len(rows) % c or c, measured_s=elapsed,
                **{name+"_ratio": sum(row[name] for row in rows)/(n*len(rows))
                   for name in ("hbm", "dram", "storage", "miss")},
                ttft_mean_ms=statistics.mean(times),
                **{f"ttft_p{p}_ms": percentile(times, p/100) for p in [50, 90, 99]},
                req_s=rate, input_tok_s=n*rate, output_tok_s=rate,
                uncached_input_tok_s=sum(row["miss"] for row in rows)/elapsed)


async def measure(session, a, spec, raw):
    n, c, source, r, k = spec
    print(f"input={n} C={c} {source} target={r:.2%} aligned={k/n:.2%}", flush=True)
    rows, elapsed = [], 0.
    expected = (k if source == "hbm" else 0, k if source == "dram" else 0, 0)
    for i in range(-a.warmup_batches*c, a.num_prompts, c):
        size = min(c, a.num_prompts-i)
        prompts = []
        for j in range(i, i+size):
            rng = random.Random(f"{a.seed}/{n}/{j}")
            prompts.append(rng.choices(range(1000, 30000), k=n))
        bodies = [payload(ids, True) for ids in prompts]
        if k:
            await asyncio.gather(*(request(session, payload(ids[:k], False), k, False)
                                   for ids in prompts))
            if source == "dram":
                await reset(session, True)
        start = time.perf_counter()
        batch = await asyncio.gather(*(request(session, b, n, True) for b in bodies))
        seconds = time.perf_counter()-start
        bad = []
        for j, row in enumerate(batch, i):
            actual = (row["hbm"], row["dram"], row["storage"])
            row.update(miss=n-row["cached"], valid=actual == expected and row["cached"] == k)
            raw.write(json.dumps(dict(input_len=n, concurrency=c, source=source, target_ratio=r,
                                      prefix_tokens=k, index=j, warmup=i < 0, batch_size=size,
                                      batch_s=seconds, **row))+"\n")
            if not row["valid"]:
                bad.append((j, actual, row["cached"]))
        raw.flush()
        if bad:
            raise RuntimeError(f"Expected (HBM, DRAM, storage)={expected}, got (index, counts, cached)={bad}")
        if i >= 0:
            elapsed += seconds
            rows.extend(batch)
            if len(rows) % (10*c) == 0:
                print(f"  {len(rows)}/{a.num_prompts}", flush=True)
    return summarize(spec, rows, elapsed)


async def run(a):
    async with aiohttp.ClientSession(base_url=a.base_url, timeout=aiohttp.ClientTimeout(total=1200),
                                     connector=aiohttp.TCPConnector(limit=max(a.concurrency))) as session:
        async with session.get("/server_info", allow_redirects=False) as resp:
            resp.raise_for_status()
            info = await resp.json()
        if not info.get("enable_hierarchical_cache"):
            raise ValueError("HiCache required")
        page = int(info.get("page_size") or 0)
        if a.align is None:
            a.align = page
        if a.align <= 0 or (page > 0 and a.align % page):
            raise ValueError(f"Choose a positive --align compatible with server page_size={page}")
        plan = list(cases(a))
        for n, c, *_ in plan:
            if n >= int(info["max_req_input_len"]) or (n+a.output_len)*c > int(info["max_total_num_tokens"]):
                raise ValueError(f"Insufficient context or GPU tokens for {n} x {c}. Check server limits.")
            if info.get("max_running_requests") and c > int(info["max_running_requests"]):
                raise ValueError(f"Increase server --max-running-requests to at least {c}")
        # Use the first case's reset to verify access before writing any results.
        await reset(session, False)
        if any(spec[2] == "dram" for spec in plan):
            await reset(session, True, expect_empty=True)
        out = a.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True)
        print("Results:", out, flush=True)
        config = {key: val for key, val in vars(a).items() if key not in ("base_url", "output_dir")}
        config["server"] = {key: info.get(key) for key in ("served_model_name", "version", "tp_size",
                            "max_running_requests", "max_total_num_tokens", "max_req_input_len", "page_size",
                            "hicache_size", "hicache_write_policy", "hicache_io_backend", "hicache_mem_layout",
                            "mamba_radix_cache_strategy", "mamba_track_interval")}
        (out/"config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        results = []
        with (out/"requests.jsonl").open("w", encoding="utf-8") as raw, \
             (out/"summary.csv").open("w", newline="", encoding="utf-8") as csvfile:
            for index, spec in enumerate(plan, 1):
                if index > 1:
                    await reset(session, False)
                print(f"[{index}/{len(plan)}]", end=" ", flush=True)
                result = await measure(session, a, spec, raw)
                if not results:
                    writer = csv.DictWriter(csvfile, fieldnames=list(result))
                    writer.writeheader()
                results.append(result)
                writer.writerow(result)
                csvfile.flush()
                (out/"summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
                print("  mean={ttft_mean_ms:.2f} ms P99={ttft_p99_ms:.2f} ms "
                      "{req_s:.3f} req/s {input_tok_s:.1f} input tok/s "
                      "HBM={hbm_ratio:.2%} DRAM={dram_ratio:.2%}".format(**result), flush=True)
        print(f"Completed {len(results)}/{len(plan)}  {out/'summary.csv'}", flush=True)
        return results


if __name__ == "__main__":
    try:
        asyncio.run(run(options()))
    except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError, ValueError, KeyError) as exc:
        raise SystemExit(f"Benchmark stopped: {type(exc).__name__}: {exc}") from exc

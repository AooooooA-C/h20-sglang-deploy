"""Paired SGLang HiCache / DRAM-only LMCache benchmark on an isolated instance."""
import secrets
import argparse
import asyncio
import csv
import json
import math
import os
import random
from dataclasses import asdict
import time
from collections import Counter
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp

def native_engine():
    from importlib.metadata import version
    if version("sglang").split("+")[0] != "1.0.0":
        raise RuntimeError("Use the SGLang v1.0.0 container")
    from sglang.benchmark import serving
    if "cached_tokens_details" not in serving.RequestFuncOutput.__dataclass_fields__:
        raise RuntimeError("SGLang benchmark lacks cache reporting")
    serving.set_global_args(argparse.Namespace(
        temperature=0., top_p=1., disable_ignore_eos=False, disable_stream=False,
        return_logprob=False, return_routed_experts=False, logprob_start_len=-1,
        top_logprobs_num=0, token_ids_logprob=None, cache_report=True, header=None))
    return serving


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
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tokenizer", help="Local tokenizer folder, defaults to server model path")
    p.add_argument("--lmcache-dram-only", action="store_true",
                   help="Confirm the LMCache daemon has only local DRAM storage")
    p.add_argument("--output-dir", type=Path, default=Path("results"))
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


async def generate(engine, a, ids):
    req = engine.RequestFuncInput(prompt=ids, api_url=a.base_url + "/generate",
        prompt_len=len(ids), output_len=1, model=a.model, lora_name=None,
        image_data=None, extra_request_body={})
    out = await engine.async_request_sglang_generate(req)
    if not out.success:
        raise RuntimeError(out.error[:800])
    if out.prompt_len != len(ids) or out.output_len != 1 or out.ttft <= 0:
        raise RuntimeError("Invalid native sample: check token counts and nonempty streamed text")
    return out


async def prime(engine, a, prefixes, c):
    groups = list(prefixes.values())
    for i in range(0, len(groups), c):
        await asyncio.gather(*(generate(engine, a, ids) for ids in groups[i:i+c]))


def counters(out):
    details = out.cached_tokens_details or {}
    if out.cached_tokens and not {"device", "host"} <= details.keys():
        raise RuntimeError("Cannot verify cache source without device/host counts")
    return dict(ttft_ms=out.ttft*1000, cached=out.cached_tokens,
                hbm=details.get("device", 0), dram=details.get("host", 0),
                storage=details.get("storage", 0))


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


async def measure(session, a, spec, raw, prefixes, strategy, reuse, engine, tokenizer):
    native_outputs = []
    n, c, source, r, plan = spec
    count = len(plan)
    planned = sum(k for k, _ in plan)/(n*count)
    print(f"input={n} C={c} {source} requests={count} target={r:.2%} aligned={planned:.4%}", flush=True)
    rows, elapsed, evict_s = [], 0., 0.
    prime_s, primed_groups, reset_s = 0., 0, 0.
    async def prepare(selected):
        nonlocal prime_s, primed_groups
        started = time.perf_counter()
        await prime(engine, a, selected, c)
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
            bodies.append(prefixes.get(group, []) + suffix)
        if source == "dram":
            evict_start = time.perf_counter()
            await reset(session, not a.lmcache_dram_only)
            evict_s += time.perf_counter() - evict_start
        start = time.perf_counter()
        outputs = await asyncio.gather(*(generate(engine, a, b) for b in bodies))
        seconds = time.perf_counter()-start
        batch = [counters(out) for out in outputs]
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
            raw.write(json.dumps(dict(input_len=n, concurrency=c, source=source, target_ratio=r,
                                      prefix_tokens=k, prefix_group=f"{k}/{slot}" if k else None,
                                      index=j, warmup=i < 0, batch_size=len(groups),
                                      batch_s=seconds, **row))+"\n")
            if not row["valid"]:
                bad.append((j, expected, actual, row["cached"]))
        raw.flush()
        if bad:
            raise RuntimeError(f"Expected (HBM, DRAM, storage) mismatch: (index, expected, actual, cached)={bad}")
        if i >= 0:
            elapsed += seconds
            rows.extend(batch)
            native_outputs.extend(outputs)
            if len(rows) % (10*c) == 0:
                print(f"  {len(rows)}/{count}", flush=True)
    inputs = [engine.DatasetRow(prompt=None, prompt_len=o.prompt_len, output_len=1)
              for o in native_outputs]
    metrics, _ = engine.calculate_metrics(inputs, native_outputs, elapsed, tokenizer, "sglang")
    if metrics.completed != count:
        raise RuntimeError("Incomplete native benchmark")
    lengths = [k for k, _ in plan]
    result = dict(model=a.model, input_len=n, concurrency=c, source=source,
                  target_ratio=r, planned_ratio=planned, requests=count, measured_s=elapsed,
                  batches=math.ceil(count/c), last_batch=count % c or c,
                  prefix_tokens=sum(lengths)/count, prefix_min=min(lengths), prefix_max=max(lengths),
                  **{key+"_ratio": sum(row[key] for row in rows)/(n*count)
                     for key in ("hbm", "dram", "storage", "miss")})
    # Keep official names, distinguishing achieved concurrency from the client limit.
    native = asdict(metrics)
    native["native_concurrency"] = native.pop("concurrency")
    result.update({k: v.item() if hasattr(v, "item") else v for k, v in native.items()})
    result.update(evict_s=evict_s, prime_s=prime_s, primed_groups=primed_groups,
                  batch_reset_s=reset_s, priming_strategy=strategy, reused_hbm_plan=reuse)
    return result


async def run(a):
    started = time.perf_counter()
    async with aiohttp.ClientSession(base_url=a.base_url, timeout=aiohttp.ClientTimeout(total=1200),
                                     connector=aiohttp.TCPConnector(limit=max(a.concurrency))) as session:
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
        a.model = info["served_model_name"]
        for key in ("OPENAI_API_KEY", "API_KEY"):
            os.environ.pop(key, None)
        # get_tokenizer uses trust_remote_code. Only load a local, user-selected directory.
        if not a.tokenizer and a.model not in {"DeepSeek-V4.1-Flash", "GLM-5.3-Flash"}:
            raise ValueError("Unknown model. Specify --tokenizer /trusted/local/directory")
        a.tokenizer = a.tokenizer or os.getenv("MODEL_PATH") or "/home/models/" + a.model
        if not Path(a.tokenizer).is_dir():
            raise ValueError("Pass --tokenizer /local/model/directory")
        engine = native_engine()
        tokenizer = engine.get_tokenizer(a.tokenizer)
        page = int(info.get("page_size") or 0)
        if a.align is None:
            a.align = page
        if a.align <= 0 or (page > 0 and a.align % page):
            raise ValueError(f"Choose a positive --align compatible with server page_size={page}")
        plan = list(cases(a))
        for n, c, source, _, groups in plan:
            if n >= int(info["max_req_input_len"]) or (n+a.output_len)*c > int(info["max_total_num_tokens"]):
                raise ValueError(f"Insufficient context or GPU tokens for {n} x {c}. Check server limits.")
            if info.get("max_running_requests") and c > int(info["max_running_requests"]):
                raise ValueError(f"Increase server --max-running-requests to at least {c}")
        policies = [priming_policy(spec, a.warmup_batches, int(info["max_total_num_tokens"]),
                                   page or a.align) for spec in plan]
        # Use the first case's reset to verify access before writing any results.
        await clear_tiers(session, lmcache)
        if not lmcache and any(spec[2] == "dram" for spec in plan):
            await reset(session, True, expect_empty=True)
        out = a.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True)
        print("Results:", out, flush=True)
        config = {key: val for key, val in vars(a).items() if key not in ("base_url", "output_dir")}
        config["sglang_client_version"] = "1.0.0"
        config["workload"] = "sglang_native_v2"
        config["server"] = {key: info.get(key) for key in ("served_model_name", "version", "tp_size",
                            "max_running_requests", "max_total_num_tokens", "max_req_input_len", "page_size",
                            "hicache_size", "hicache_write_policy", "hicache_io_backend", "hicache_mem_layout",
                            "mamba_radix_cache_strategy", "mamba_track_interval")}
        (out/"config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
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
                    result = await measure(session, a, spec, raw, prefixes, strategy, reuse, engine, tokenizer)
                    result.update(backend=a.backend, shared_budget_tokens=estimate)
                    if not results:
                        writer = csv.DictWriter(csvfile, fieldnames=list(result))
                        writer.writeheader()
                    results.append(result)
                    writer.writerow(result)
                    csvfile.flush()
                    (out/"summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
                    print("  mean={mean_ttft_ms:.2f} ms P50={median_ttft_ms:.2f} ms "
                          "{request_throughput:.3f} req/s {input_throughput:.1f} input tok/s "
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

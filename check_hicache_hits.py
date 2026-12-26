"""Probe SGLang /generate prefix hit sources. Python 3, standard library."""
import argparse
import json
import math
import os
import random
import time
import urllib.error
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def flush_hbm(http, base, key, lmcache=False):
    url = base.rstrip("/") + ("/flush_cache?timeout=60" if lmcache else "/flush_hbm_cache")
    deadline = time.monotonic() + 60
    while True:
        req = urllib.request.Request(url, method="POST",
                                     headers={"Authorization": "Bearer " + key} if key else {})
        try:
            with http.open(req, timeout=120) as response:
                if lmcache:
                    if not response.read().startswith(b"Cache flushed."):
                        raise SystemExit("Unexpected /flush_cache response")
                    return "SGLang cache reset, checking LMCache"
                result = json.load(response)
            if result.get("reason") not in {"evicted", "empty"}:
                raise SystemExit("Unexpected HBM flush response")
            return result
        except urllib.error.HTTPError as exc:
            detail = exc.read(2048).decode(errors="replace")
            if exc.code == 409 and time.monotonic() < deadline:
                if json.loads(detail).get("reason") in {"busy", "protected"}:
                    time.sleep(.5)
                    continue
            raise SystemExit(f"HBM flush HTTP {exc.code}: {detail}") from exc


def probe(base, evict=False, flush=False):
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    key = os.environ.get("SGLANG_ADMIN_API_KEY")

    def call(path, payload=None):
        req = urllib.request.Request(
            base.rstrip("/") + path,
            None if payload is None else json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        with http.open(req, timeout=1200) as response:
            return json.load(response)

    def send(ids, label=None):
        result = call("/generate", {
            "input_ids": ids, "stream": False,
            "sampling_params": {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True},
        })
        m = result["meta_info"]
        n, hit = m["prompt_tokens"], m["cached_tokens"]
        if n != len(ids) or m["completion_tokens"] != 1:
            raise RuntimeError("Unexpected token counts")
        if not label:
            return
        d = m.get("cached_tokens_details") or {}
        if hit and not {"device", "host"} <= d.keys():
            raise RuntimeError("Missing cached_tokens_details; cannot attribute hits")
        gpu, host, storage = (d.get(k, 0) for k in ("device", "host", "storage"))
        if gpu + host + storage != hit:
            raise RuntimeError(f"Cache count mismatch: {hit}, {d}")
        print(f"{label}: prompt={n} cached={hit} HBM={gpu} ({gpu/n:.2%}) "
              f"DRAM={host} ({host/n:.2%}) storage={storage} miss={n-hit}", flush=True)
        return gpu, host, storage

    rng = random.Random()
    def tokens(n):
        return [rng.randrange(1000, 30000) for _ in range(n)]

    info = call("/server_info")
    lmcache = bool(info.get("enable_lmcache"))
    if lmcache == bool(info.get("enable_hierarchical_cache")):
        raise SystemExit("Enable exactly one of HiCache and LMCache")
    cap = int(info["max_total_num_tokens"])
    print("GPU token capacity:", cap)
    prefix = tokens(4096)
    target = prefix + [30101] + tokens(255)
    alternate = [30100] + tokens(255)
    if send(prefix, "1 cold") != (0, 0, 0):
        raise SystemExit("Expected a cold prefix")
    if send(prefix + alternate, "2 immediate reuse") != (len(prefix), 0, 0):
        raise SystemExit("Pure HBM hit not confirmed")
    if evict:
        chunk = min(65536, int(info["max_req_input_len"]) - 1)
        count = math.ceil(cap / chunk) + 1
        time.sleep(3)
        for i in range(count):
            print(f"Eviction pressure {i+1}/{count} ({chunk} tokens)", flush=True)
            send(tokens(chunk))
        time.sleep(3)
    if flush:
        print("HBM eviction:", flush_hbm(http, base, key, lmcache), flush=True)
    if evict or flush:
        hits = send(target, "3 after eviction")
        if lmcache:
            if hits not in ((0, 0, len(prefix)), (0, len(prefix), 0)):
                raise SystemExit("Pure LMCache reuse not confirmed")
            print(f"PASS: {len(prefix)} prefix tokens loaded from LMCache")
            return
        if hits != (0, len(prefix), 0):
            raise SystemExit("Pure DRAM reuse of the full prefix was not confirmed.")
        print(f"PASS: {len(prefix)} prefix tokens loaded from DRAM")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="SGLang base URL without /v1")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evict", action="store_true", help="Disrupt GPU cache with long requests")
    mode.add_argument("--flush-hbm", action="store_true", help="Use the optional HBM admin endpoint")
    args = parser.parse_args()
    probe(args.base, args.evict, args.flush_hbm)

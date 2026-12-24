"""Probe SGLang /generate prefix hit sources. Python 3, standard library."""
import argparse
import json
import math
import random
import time
import urllib.request


def probe(base, evict=False):
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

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
    if not info.get("enable_hierarchical_cache"):
        raise SystemExit("HiCache is disabled")
    cap = int(info["max_total_num_tokens"])
    print("GPU token capacity:", cap)
    prefix = tokens(4096)
    send(prefix, "1 cold")
    send(prefix + [30100] + tokens(255), "2 immediate reuse")
    if evict:
        chunk = min(65536, int(info["max_req_input_len"]) - 1)
        count = math.ceil(cap / chunk) + 1
        time.sleep(3)
        for i in range(count):
            print(f"Eviction pressure {i+1}/{count} ({chunk} tokens)", flush=True)
            send(tokens(chunk))
        time.sleep(3)
        hits = send(prefix + [30101] + tokens(255), "3 after pressure")
        if hits != (0, len(prefix), 0):
            raise SystemExit("Pure DRAM reuse of the full prefix was not confirmed.")
        print("PASS: 4096 prefix tokens loaded from DRAM")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="SGLang base URL without /v1")
    parser.add_argument("--evict", action="store_true", help="Disrupt GPU cache with long requests")
    args = parser.parse_args()
    probe(args.base, args.evict)

"""Compare the latest complete DeepSeek runs or two explicitly selected result directories."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results" / "dsv41"
KEYS = [(n, c, s) for n in (4096, 32768, 65536) for c in (1, 8) for s in ("cold", "hbm", "dram")]


def read(directory, backend):
    if not directory:
        directory = max((ROOT / backend).glob("*/summary.csv"), default=None)
        if directory is None:
            raise ValueError(f"Missing {backend} results")
        directory = directory.parent
    print(backend, directory)
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if cfg["server"]["served_model_name"] != "DeepSeek-V4.1-Flash" or cfg["backend"] != backend:
        raise ValueError(f"Wrong model or backend in {directory}")
    rows = {}
    with (directory / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = (int(r["input_len"]), int(r["concurrency"]), r["source"])
            if key in rows or r["backend"] != backend:
                raise ValueError(f"Duplicate or wrong backend: {key}")
            planned = float(r["planned_ratio"])
            if abs(planned - (0 if key[2] == "cold" else 0.9)) > 0.01:
                raise ValueError(f"Unexpected planned ratio: {key}")
            for tier in ("hbm", "dram", "storage"):
                if not math.isclose(float(r[tier+"_ratio"]), planned if key[2] == tier else 0, abs_tol=1e-8):
                    raise ValueError(f"Unexpected {tier} hits: {key}")
            rows[key] = r
    if set(rows) != set(KEYS):
        raise ValueError(f"Expected 18 complete scenarios in {directory}")
    return cfg, rows


def compare(hdir=None, ldir=None):
    hc, h = read(hdir, "hicache")
    lc, l = read(ldir, "lmcache")
    for field in ("warmup_batches", "output_len", "workload"):
        if hc[field] != lc[field]:
            raise ValueError(f"Different {field}")
    out = ROOT / "comparison.csv"
    records = []
    for key in KEYS:
        a, b = h[key], l[key]
        for field in ("requests", "batches", "prefix_tokens", "prefix_min", "prefix_max", "priming_strategy"):
            if a[field] != b[field]:
                raise ValueError(f"Different {field}: {key}")
        record = dict(zip(("input_len", "concurrency", "source"), key))
        for field in ("client_ttft_mean_ms", "input_tok_s", "server_ttft_mean_ms",
                      "prefill_latency_mean_ms", "queue_time_mean_ms", "req_s"):
            for name, row in (("hicache", a), ("lmcache", b)):
                record[name+"_"+field] = row[field]
        ttft = 100 * (1 - float(b["client_ttft_mean_ms"]) / float(a["client_ttft_mean_ms"]))
        tps = 100 * (float(b["input_tok_s"]) / float(a["input_tok_s"]) - 1)
        record.update(lmcache_ttft_reduction_pct=round(ttft, 2), lmcache_input_gain_pct=round(tps, 2))
        print(f"{key[0]:5} C={key[1]} {key[2]:4}  TTFT reduction {ttft:+6.1f}%  input gain {tps:+6.1f}%")
        records.append(record)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hicache", nargs="?", type=Path)
    parser.add_argument("lmcache", nargs="?", type=Path)
    args = parser.parse_args()
    if bool(args.hicache) != bool(args.lmcache):
        parser.error("Specify both result directories or neither")
    compare(args.hicache, args.lmcache)

"""Compare HiCache DRAM rows from two benchmark result directories."""
import csv
import json
import math
from pathlib import Path
import sys


def read(folder):
    config = folder / "config.json"
    cfg = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
    rows = {}
    with (folder / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["source"] != "dram" or row["backend"] != "hicache":
                continue
            key = int(row["input_len"]), int(row["concurrency"])
            if (key in rows or float(row["hbm_ratio"]) != 0 or float(row["storage_ratio"]) != 0
                    or float(row["target_ratio"]) != .9 or not float(row["dram_ratio"]) > 0
                    or not math.isclose(float(row["dram_ratio"]), float(row["planned_ratio"]), abs_tol=1e-6)):
                raise ValueError(f"Duplicate or invalid DRAM case {folder} {key}")
            rows[key] = row
    return cfg, rows


def compare(old, new):
    a, left = read(old)
    b, right = read(new)
    x, y = a.get("server", {}), b.get("server", {})
    if x and y and x.get("served_model_name") != y.get("served_model_name"):
        raise ValueError("Cannot compare different models")
    notes = [k for k in y if x.get(k) != y[k]]
    notes += [k for k in ("seed", "global_warmup", "warmup_batches") if a.get(k) != b.get(k)]
    if not x or not y:
        notes.append("missing server config")
    if a.get("dram_eviction") != "flush":
        notes.append("baseline eviction unverified")
    if left.keys() != right.keys():
        print("Unpaired cases skipped:", left.keys() ^ right.keys())
    output = []
    for key in sorted(left.keys() & right.keys()):
        l, r = left[key], right[key]
        diff = notes + [k for k in ("requests", "planned_ratio", "prefix_min", "prefix_max")
                        if not math.isclose(float(l[k]), float(r[k]), abs_tol=1e-6)]
        row = dict(input_len=key[0], concurrency=key[1], warnings=" | ".join(diff))
        for name in ("ttft_mean_ms", "input_tok_s"):
            base, pressure = float(l[name]), float(r[name])
            row["old_"+name] = base
            row["pressure_"+name] = pressure
            row[name+"_delta_pct"] = round(100*(pressure/base-1), 3)
        print(row)
        output.append(row)
    if not output:
        raise ValueError("No paired HiCache DRAM cases")
    with (new/"comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    return output


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 hicache_pressure/compare.py OLD_DIRECTORY PRESSURE_DIRECTORY")
    compare(Path(sys.argv[1]), Path(sys.argv[2]))

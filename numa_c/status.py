"""Record health and counters for all four pools without duplicating aggregate totals."""
import json
from pathlib import Path
import socket
import sys
import urllib.request


def find(obj, field):
    if isinstance(obj, dict):
        if field in obj:
            return obj[field]
        for value in obj.values():
            result = find(value, field)
            if result is not None:
                return result
    return None


def main(pid, out):
    args = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
    port = int(args[args.index("--port")+1])
    http = int(args[args.index("--http-port")+1])
    expected = int(args[args.index("--pool-gb")+1]) * 10**9
    with socket.create_connection(("127.0.0.1", port), timeout=5):
        pass
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for endpoint in ("healthcheck", "status"):
        with opener.open(f"http://127.0.0.1:{http}/{endpoint}", timeout=10) as response:
            data = json.load(response)
        (out / (endpoint + ".json")).write_text(json.dumps(data, indent=2))
        if endpoint == "healthcheck" and data.get("status") != "healthy":
            raise SystemExit("Unhealthy MP")
    pools = find(data, "l1_managers")
    if not isinstance(pools, dict) or set(pools) != {f"numa{i}" for i in range(4)}:
        raise SystemExit("Missing per-pool status, inspect status.json")
    for name, pool in sorted(pools.items()):
        size = find(pool, "memory_configured_bytes")
        used = find(pool, "memory_used_bytes")
        count = find(pool, "total_object_count")
        print(f"{name} configured={size} used={used} objects={count}")
        if size != expected or used is None or count is None:
            raise SystemExit("Missing counters or unexpected capacity")
    print("Healthy MP, four pools. Evidence:", out)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))

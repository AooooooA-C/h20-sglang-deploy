"""Inspect and stop the local LMCache MP launched by start_lmcache.sh."""
import argparse
import json
import os
from pathlib import Path
import re
import select
import signal
import socket
import subprocess
import sys
import urllib.request

LOGS = Path(os.getenv("LOG_PATH") or "logs")
CLI = (os.getenv("LMCACHE_VENV") or "/opt/sglang100-lmcache059-mp") + "/bin/lmcache"
MP = os.getenv("LMCACHE_PORT") or "5556"
HTTP = os.getenv("LMCACHE_HTTP_PORT") or "18080"


def cmdline(pid):
    try:
        return (Path("/proc") / str(pid) / "cmdline").read_bytes().decode(
            errors="replace").rstrip("\0").split("\0")
    except OSError:
        return []


def matches(args):
    if args and Path(args[0]).name.startswith("python"):
        args = args[1:]
    return args[:10] == [CLI, "server", "--host", "127.0.0.1", "--port", MP,
                         "--http-host", "127.0.0.1", "--http-port", HTTP]


def find_server():
    servers = []
    engines = []
    for path in Path("/proc").glob("[0-9]*"):
        args = cmdline(path.name)
        if matches(args):
            servers.append(int(path.name))
        if "--enable-lmcache" in args and any("sglang" in arg for arg in args):
            engines.append(int(path.name))
    return servers, engines


def log_for(pid):
    for path in sorted(LOGS.glob("lmcache_mp_*.log"), reverse=True):
        with path.open(errors="replace") as f:
            if f"LMCACHE_PID={pid}" in f.read(8192).splitlines():
                # Background mode writes directly to the log; foreground uses tee.
                fd = Path(f"/proc/{pid}/fd/1")
                try:
                    if fd.is_file() and not fd.samefile(path):
                        continue
                except OSError:
                    continue
                return path


def progress(path, pid):
    ids = set()
    devices = set()
    allocation = ""
    with path.open(errors="replace") as f:
        for line in f:
            if m := re.search(r"Registered KV cache for GPU ID (\d+)", line):
                ids.add(m[1])
            if m := re.search(r"Initialized cuda stream on device cuda:(\d+)", line):
                devices.add(m[1])
            if "LazyMemoryAllocator" in line and "now total is" in line:
                allocation = line.split("now total is")[-1].split(")")[0] + ")"
    print("MP log:", path)
    if "--no-l1-use-lazy" in cmdline(pid):
        print("L1 allocator: non-lazy (--no-l1-use-lazy). No lazy expansion counter.")
    else:
        print("Pinned memory:", allocation.strip() or "unknown")
    print("Cumulative registration IDs:", len(ids), "CUDA devices seen:", sorted(devices))


def counters(data):
    if isinstance(data, dict):
        for key, value in data.items():
            if key in ("total_object_count", "memory_used_bytes", "memory_total_bytes",
                       "memory_configured_bytes") and isinstance(value, (int, float)):
                yield f"{key}={value}"
            else:
                yield from counters(value)
    elif isinstance(data, list):
        for item in data:
            yield from counters(item)


def check(servers, engines):
    print("Local MP PIDs:", servers, "SGLang LMCache launch PIDs:", engines)
    for pid in servers:
        if path := log_for(pid):
            progress(path, pid)
        else:
            print("No matching launch log. Check LOG_PATH.")
    try:
        with socket.create_connection(("127.0.0.1", int(MP)), timeout=2):
            print("MP TCP", MP, "open")
    except OSError as exc:
        print("MP TCP", MP, exc)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for route in ("healthcheck", "status"):
        try:
            with opener.open(f"http://127.0.0.1:{HTTP}/{route}", timeout=3) as response:
                data = json.load(response)
            if route == "healthcheck":
                print(route, data)
            else:
                print("Cache counters:", *sorted(set(counters(data))))
        except (OSError, ValueError) as exc:
            print(route, exc)
    sys.stdout.flush()
    for command in (["free", "-h"],
                    ["nvidia-smi", "--query-gpu=index,memory.used,memory.free", "--format=csv"],
                    ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv"]):
        try:
            subprocess.run(command, timeout=10, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            print("Inspection failed:", exc)


def stop(servers, engines, force):
    if not servers:
        sys.exit("No matching MP in this PID namespace. No signal sent.")
    if len(servers) != 1 or engines:
        sys.exit(f"Refusing stop: MP={servers}, active SGLang={engines}. Stop inference first.")
    pid = servers[0]
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        sys.exit("Linux pidfd support required. No signal sent.")
    fd = os.pidfd_open(pid)
    try:
        if not log_for(pid) or not matches(cmdline(pid)):
            sys.exit("Cannot verify MP command and launch log. No signal sent.")
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        print(f"Sending TERM to LMCache PID {pid}. Waiting up to 30s.", flush=True)
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        if not poll.poll(30000):
            if not force:
                sys.exit("Still running. Inspect before retrying with --force.")
            print("Sending KILL to the same MP process.", flush=True)
            signal.pidfd_send_signal(fd, signal.SIGKILL)
            if not poll.poll(10000):
                sys.exit("MP exit not confirmed.")
        print("MP exited. Check GPU and host memory below.")
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("check")
    actions.add_parser("stop").add_argument("--force", action="store_true")
    options = parser.parse_args()
    processes = find_server()
    if options.action == "check":
        check(*processes)
    else:
        stop(*processes, options.force)

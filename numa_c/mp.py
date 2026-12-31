"""Isolated LMCache 0.5.9 MP experiment for one H20 TP8 / PP1 replica."""
import argparse
from collections import Counter
import ctypes as ct
from importlib import metadata
import json
import os
from pathlib import Path
import shlex
import socket
import sys

NODES = (0, 0, 1, 1, 2, 2, 3, 3)
TAGS = tuple(f"numa{i}" for i in range(4))
POLICY = "h20_local_tp8"


def server_args(gb, port, http):
    if not 1 <= gb <= 128 or not 0 < port < 65536 or not 0 < http < 65536 or port == http:
        raise ValueError("Expected 1..128 GB per node and two distinct TCP ports")
    args = ["server", "--host", "127.0.0.1", "--port", str(port),
            "--http-host", "127.0.0.1", "--http-port", str(http),
            "--chunk-size", "256", "--eviction-policy", "LRU",
            "--supported-transfer-mode", "lmcache_driven"]
    for tag in TAGS:
        args.extend(["--l1-manager", json.dumps(dict(
            type="DRAM", tag=tag, size_gb=gb * 10**9 / 2**30, use_lazy=False))])
    return args


def route(keys, managers, rank_map):
    ids = {m.config.tag: m.l1_manager_id for m in managers}
    if len(managers) != 4 or ids.keys() != set(TAGS) or len(set(ids.values())) != 4:
        raise ValueError("Expected four unique NUMA managers")
    targets = {}
    for key in keys:
        # Use the canonical KV shard owner, including for replicated groups.
        if key.kv_rank not in rank_map:
            raise ValueError(f"Unexpected KV topology {key.kv_rank!r}, require TP8 PP1")
        worker = rank_map[key.kv_rank]
        targets.setdefault(ids[TAGS[NODES[worker]]], []).append(key)
    return targets


def sample(ptr, size, count=256):
    """Query pages without migrating them. Fail closed on permission errors."""
    page = os.sysconf("SC_PAGE_SIZE")
    start = (ptr + page - 1) // page * page
    pages = (ptr + size - start) // page
    if pages < count:
        raise ValueError("Buffer too small for NUMA sampling")
    addrs = (ct.c_void_p * count)(*(start + (i * pages // count) * page
                                    for i in range(count)))
    status = (ct.c_int * count)()
    move = ct.CDLL("libnuma.so.1", use_errno=True).numa_move_pages
    move.argtypes = [ct.c_int, ct.c_ulong, ct.POINTER(ct.c_void_p),
                     ct.POINTER(ct.c_int), ct.POINTER(ct.c_int), ct.c_int]
    if move(0, count, addrs, None, status, 0) != 0:
        raise OSError(ct.get_errno(), "NUMA page query failed, check container permissions")
    return dict(Counter(status))


def topology():
    cuda = ct.CDLL("libcuda.so.1")
    count = ct.c_int()
    if cuda.cuInit(0) or cuda.cuDeviceGetCount(ct.byref(count)) or count.value != 8:
        raise RuntimeError("Expected eight visible CUDA devices")
    actual = []
    for rank in range(8):
        bus = ct.create_string_buffer(32)
        device = ct.c_int()
        if cuda.cuDeviceGet(ct.byref(device), rank) or cuda.cuDeviceGetPCIBusId(
                bus, len(bus), device):
            raise RuntimeError(f"Cannot identify GPU {rank}")
        pci = bus.value.decode().lower()
        node = int(Path("/sys/bus/pci/devices", pci, "numa_node").read_text())
        print(f"GPU={rank} PCI={pci} NUMA={node}", flush=True)
        actual.append(node)
    if tuple(actual) != NODES:
        raise RuntimeError(f"Unexpected GPU topology {actual}")
    probe = ct.create_string_buffer(16384)
    if min(sample(ct.addressof(probe), len(probe), 1)) < 0:
        raise RuntimeError("NUMA query returned an invalid page")


def install(pool_bytes):
    # Only this interpreter is changed. Use upstream L1 owners for reads and cleanup.
    from lmcache.v1.distributed.api import ObjectKey
    from lmcache.v1.distributed.storage_controllers.write_policy import (
        WritePolicy, register_write_policy)
    from lmcache.v1.distributed.storage_manager import StorageManager
    from lmcache.v1.distributed.memory_manager import l1_memory_manager as memory
    from lmcache.v1.system_detection import NUMAMapping

    ranks = {ObjectKey.ComputeKVRank(8, i, 8, i): i for i in range(8)}
    seen = set()

    class Local(WritePolicy):
        def select_write_targets(self, keys, l1_managers):
            targets = route(keys, l1_managers, ranks)
            for owner, group in targets.items():
                for key in group:
                    worker = ranks[key.kv_rank]
                    if worker not in seen:
                        seen.add(worker)
                        print(f"FIRST_ROUTE worker={worker} node={NODES[worker]} manager={owner}",
                              flush=True)
            return targets

    register_write_policy(POLICY, Local)
    original = StorageManager.__init__
    configs = {}

    def init(self, config):
        pools = config.l1_manager_configs
        if tuple(c.tag for c in pools) != TAGS or config.l2_adapter_config.adapters:
            raise ValueError("Expected only four local DRAM pools")
        config.write_policy = POLICY
        configs.update({id(c.memory_config): i for i, c in enumerate(pools)})
        original(self, config)
        if configs or not isinstance(self._write_policy, Local):
            raise RuntimeError("NUMA allocator or policy was not installed")
        print("NUMA_C_READY pools=4 policy=" + POLICY, flush=True)

    def allocate(config):
        node = configs.pop(id(config))
        if (config.size_in_bytes != pool_bytes or config.use_lazy or config.shm_name
                or config.use_hugepages or config.devdax_path):
            raise ValueError("Unexpected L1 settings")
        # The MP allocation thread may have any current GPU. Each arena has
        # exactly one target node regardless of the thread's CUDA context.
        allocator = memory.MixedMemoryAllocator(
            pool_bytes, align_bytes=config.align_bytes,
            numa_mapping=NUMAMapping({i: node for i in range(8)}))
        try:
            counts = sample(allocator.buffer.data_ptr(), pool_bytes)
            print(f"POOL tag={TAGS[node]} bytes={pool_bytes} sample={counts}", flush=True)
            if counts != {node: 256}:
                raise RuntimeError(f"Page placement mismatch for node {node}")
        except BaseException:
            allocator.close()
            raise
        return allocator

    StorageManager.__init__ = init
    memory.create_memory_allocator = allocate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--pool-gb", type=int, default=128)
    p.add_argument("--port", type=int, default=5557)
    p.add_argument("--http-port", type=int, default=18083)
    a = p.parse_args()
    args = server_args(a.pool_gb, a.port, a.http_port)
    print("NUMA C MP arguments", shlex.join(args), flush=True)
    if a.dry_run:
        return
    dist = metadata.distribution("lmcache")
    if dist.version.split("+")[0] != "0.5.9":
        raise RuntimeError(f"Requires LMCache 0.5.9, found {dist.version}")
    for port in (a.port, a.http_port):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    budget = a.pool_gb * 10**9
    free = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])*1024
    limit = Path("/sys/fs/cgroup/memory.max")
    if limit.exists() and limit.read_text().strip().isdigit():
        free = min(free, int(limit.read_text()) - int(limit.with_name("memory.current").read_text()))
    if free < 4 * budget + 10 * 2**30:
        raise RuntimeError("Insufficient available RAM for four pools and 10 GiB reserve")
    topology()
    cli = next(e for e in dist.entry_points if e.group == "console_scripts" and e.name == "lmcache")
    sys.argv = ["lmcache", *args]
    entry = cli.load()
    install(budget)
    sys.exit(entry())


if __name__ == "__main__":
    main()

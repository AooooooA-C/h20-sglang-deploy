"""CPU-only checks. Run python3 -m unittest discover -s numa_c."""
import json
import sys
from types import SimpleNamespace as NS, ModuleType
import unittest
from unittest.mock import patch

import mp
import status


def packed(worker):
    return (8 << 24) | (worker << 16) | (8 << 8) | worker


class TestPools(unittest.TestCase):
    def setUp(self):
        self.managers = [NS(config=NS(tag=t), l1_manager_id=11+i)
                         for i, t in enumerate(mp.TAGS)]
        self.ranks = {packed(i): i for i in range(8)}

    def test_cli(self):
        args = mp.server_args(128, 5557, 18083)
        specs = [json.loads(args[i+1]) for i, a in enumerate(args) if a == "--l1-manager"]
        self.assertEqual([s["tag"] for s in specs], list(mp.TAGS))
        self.assertEqual([s["size_gb"] * 2**30 for s in specs], [128000000000]*4)
        self.assertFalse(any(s["use_lazy"] for s in specs))
        self.assertNotIn("--l1-size-gb", args)
        with self.assertRaises(ValueError):
            mp.server_args(128, 1, 1)

    def test_tp_and_shared(self):
        keys = [NS(kv_rank=k) for k in self.ranks]
        out = mp.route(keys + keys[:1], self.managers[::-1], self.ranks)
        self.assertEqual(out[11], keys[:2] + keys[:1])
        for i in range(1, 4):
            self.assertEqual(out[11+i], keys[2*i:2*i+2])

    def test_reject(self):
        with self.assertRaises(ValueError):
            mp.route([NS(kv_rank=0)], self.managers, self.ranks)
        with self.assertRaises(ValueError):
            mp.route([], self.managers[:3], self.ranks)

    def test_status(self):
        self.assertEqual(status.find({"storage": {"l1_managers": 4}}, "l1_managers"), 4)
        self.assertIsNone(status.find({}, "l1_managers"))

    def simulate(self, misplaced=False):
        modules = {}
        def module(path, **attrs):
            name = "lmcache"
            parent = modules.setdefault(name, ModuleType(name))
            for part in path.split("."):
                name += "." + part
                child = modules.setdefault(name, ModuleType(name))
                setattr(parent, part, child)
                parent = child
            vars(parent).update(attrs)
            return parent

        policies = {}
        allocated = []
        module("v1.distributed.api", ObjectKey=NS(ComputeKVRank=lambda w, r, l, i: packed(i)))
        module("v1.distributed.storage_controllers.write_policy", WritePolicy=object,
               register_write_policy=policies.__setitem__)
        module("v1.system_detection", NUMAMapping=lambda mapping: mapping)

        def alloc(size, align_bytes, numa_mapping):
            node = numa_mapping[0]
            self.assertEqual(set(numa_mapping.values()), {node})
            allocated.append(node)
            return NS(buffer=NS(data_ptr=lambda: node), close=allocated.pop)
        memory = module("v1.distributed.memory_manager.l1_memory_manager",
                        MixedMemoryAllocator=alloc)

        class Storage:
            def __init__(self, config):
                self._write_policy = policies[config.write_policy]()
                for pool in config.l1_manager_configs:
                    memory.create_memory_allocator(pool.memory_config)

        module("v1.distributed.storage_manager", StorageManager=Storage)
        pools = [NS(tag=t, memory_config=NS(size_in_bytes=1024, use_lazy=False,
                    shm_name="", use_hugepages=False, devdax_path=None, align_bytes=4096))
                 for t in mp.TAGS]
        with patch.dict(sys.modules, modules), patch.object(
                mp, "sample", side_effect=lambda ptr, n: {ptr + int(misplaced): 256}):
            mp.install(1024)
            store = Storage(NS(l1_manager_configs=pools, l2_adapter_config=NS(adapters=[])))
            self.assertEqual(allocated, [0, 1, 2, 3])
            key = NS(kv_rank=packed(7))
            self.assertEqual(store._write_policy.select_write_targets([key], self.managers),
                             {14: [key]})

    def test_install(self):
        self.simulate()

    def test_refuse_remote(self):
        with self.assertRaisesRegex(RuntimeError, "placement mismatch"):
            self.simulate(True)

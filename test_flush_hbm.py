"""Offline scheduler and client tests. Run python3 -m unittest -v test_flush_hbm."""
import contextlib
import io
import json
import os
import unittest
import urllib.error
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import check_hicache_hits as probe
from hbm.hbm_control import _step
from hbm.prepare import add_hit_log, HIT_ANCHOR


class HitLogTest(unittest.TestCase):
    def test_first_chunk_tp0_only(self):
        code = add_hit_log("if not req._cache_breakdown_computed:\n" + HIT_ANCHOR)
        for rank, gpu, host, storage in [(0,0,0,0), (0,256,0,0), (0,0,256,0),
                                         (0,256,256,0), (0,0,0,256), (1,256,256,0)]:
            req = NS(_cache_breakdown_computed=False, rid="abc", origin_input_ids=range(1024),
                     prefix_len=gpu+host+storage, host_hit_length=host+storage+128,
                     host_loaded_length=host+storage, mamba_host_hit_length=64,
                     cached_tokens_device=gpu, cached_tokens_host=host, cached_tokens_storage=storage)
            logger = Mock()
            for _ in range(2):
                exec(code, dict(req=req, logger=logger, get_parallel=lambda: NS(tp_rank=rank)))
            if rank:
                logger.info.assert_not_called()
                continue
            logger.info.assert_called_once()
            fmt, *values = logger.info.call_args.args
            self.assertIn(f"req.prefix_len={gpu+host+storage} req.host_hit_length={host+storage+128} "
                          f"req.host_loaded_length={host+storage} req.mamba_host_hit_length=64 ",
                          fmt % tuple(values))
            self.assertIn(f"req.cached_tokens_device={gpu} req.cached_tokens_host={host} "
                          f"req.cached_tokens_storage={storage} mixed_hbm_dram={bool(gpu and host)}",
                          fmt % tuple(values))
        for invalid in ("", code, HIT_ANCHOR * 2):
            with self.assertRaises(ValueError):
                add_hit_log(invalid)


class DeviceTest(unittest.TestCase):
    def setUp(self):
        self.cache = c = Mock()
        c.full_evictable_size.return_value = 4096
        c.mamba_evictable_size.return_value = 2
        c.full_protected_size.return_value = 0
        c.mamba_protected_size.return_value = 0
        c.cache_controller.mem_pool_host.available_size.return_value = 10000
        c.host_pool_group.get_pool.return_value.available_size.return_value = 300
        c.evict.side_effect = self.evict
        self.scheduler = NS(tree_cache=c, is_fully_idle=lambda: True, flush_wrapper=NS(_pending=None))

    def evict(self, params):
        self.assertEqual((params.num_tokens, params.mamba_num), (4096, 2))
        self.cache.full_evictable_size.return_value = 0
        self.cache.mamba_evictable_size.return_value = 0

    def step(self, gather=lambda x: [x]*8):
        return _step(self.scheduler, gather, NS, "mamba")

    def test_evict_and_empty(self):
        code, result = self.step()
        self.assertEqual((code, result['tp_ranks'], result['reason']), (200,8,"evicted"))
        self.assertEqual(self.step()[1]["reason"], "empty")
        self.cache.evict.assert_called_once()
        self.cache.reset.assert_not_called()
        self.cache.cache_controller.mem_pool_host.clear.assert_not_called()

    def test_busy_protected_or_rank_mismatch(self):
        self.scheduler.flush_wrapper._pending = object()
        self.assertEqual(self.step()[0],409)
        self.scheduler.flush_wrapper._pending = None
        self.assertEqual(self.step(lambda x: [x,(409,"busy",{})])[0],409)
        self.assertEqual(self.step(lambda x: [x,(200,"ready",{})])[0],409)
        self.cache.mamba_protected_size.return_value = 1
        self.assertEqual(self.step()[0],409)
        self.cache.evict.assert_not_called()

    def test_window_eviction(self):
        c = self.cache
        c._window_sub_pools_by_slot.return_value = {1: "swa", 2: "index"}
        c.window_evictable_size.side_effect = [256, 512, 0, 0]
        c.window_protected_size.return_value = 0
        def evict(params):
            self.assertEqual(params.window_num_tokens, {"swa": 256, "index": 512})
            self.assertEqual(params.mamba_num, 0)
            c.full_evictable_size.return_value = 0
        c.evict.side_effect = evict
        self.assertEqual(_step(self.scheduler, lambda x: [x]*8, NS, None)[0], 200)

    def test_incomplete(self):
        self.cache.evict.side_effect = None
        self.assertEqual(self.step()[0],422)

    def test_unbacked(self):
        def fail(p):
            self.evict(p)
            self.cache._hbm_probe_dropped += 256
        self.cache.evict.side_effect = fail
        self.assertEqual(self.step()[1]["unbacked_tokens"],256)

    def test_host_change(self):
        self.cache.cache_controller.mem_pool_host.available_size.side_effect = [10000,10001]
        self.assertEqual(self.step()[0],500)


class ClientTest(unittest.TestCase):
    def test_no_key(self):
        self.check_probe("")

    def test_probe(self):
        self.check_probe("test")

    def test_lmcache_probe(self):
        self.check_probe("", mp=True)

    def check_probe(self, key, mp=False):
        calls = []
        def serve(req, timeout):
            path = req.selector
            calls.append(path)
            if mp and path == '/flush_cache?timeout=60':
                self.assertEqual(req.get_method(), "POST")
                return io.BytesIO(b"Cache flushed.\n")
            if path == '/flush_hbm_cache':
                self.assertEqual(req.get_method(), "POST")
                self.assertEqual(req.get_header("Authorization"), "Bearer " + key if key else None)
                if calls.count(path) == 1:
                    raise urllib.error.HTTPError(req.full_url,409,"busy",{},io.BytesIO(b'{"reason":"busy"}'))
                return io.BytesIO(b'{"reason":"evicted"}')
            self.assertIsNone(req.get_header("Authorization"))
            if path == '/server_info':
                if mp:
                    return io.BytesIO(b'{"enable_lmcache":true,"max_total_num_tokens":589824}')
                return io.BytesIO(b'{"enable_hierarchical_cache":true,"max_total_num_tokens":294912,"max_req_input_len":69627}')
            self.assertEqual(path,'/generate')
            tokens = json.loads(req.data)["input_ids"]
            n = calls.count(path)
            if n==1:
                self.prefix = tokens
                self.assertEqual(len(tokens),4096)
            else:
                self.assertEqual(tokens[:len(self.prefix)],self.prefix)
            hit = len(self.prefix) if n>1 else 0
            meta = dict(prompt_tokens=len(tokens), completion_tokens=1, cached_tokens=hit,
                        cached_tokens_details=dict(device=hit if n==2 else 0,host=hit if n==3 else 0))
            if mp and n == 3:
                meta["cached_tokens_details"] = dict(device=0,host=0,storage=hit)
            return io.BytesIO(json.dumps(dict(meta_info=meta)).encode())

        with patch.dict(os.environ, SGLANG_ADMIN_API_KEY=key), \
                patch.object(probe.urllib.request,'build_opener',return_value=NS(open=serve)), \
                patch.object(probe.time,"sleep"),contextlib.redirect_stdout(io.StringIO()) as output:
            probe.probe("http://localhost", flush=True)
            self.assertIn("PASS:",output.getvalue())
            self.assertEqual(calls.count("/generate"),3)
            self.assertEqual(calls.count("/flush_hbm_cache"),0 if mp else 2)
            self.assertEqual(calls.count("/flush_cache?timeout=60"),int(mp))


if __name__=="__main__":
    unittest.main()

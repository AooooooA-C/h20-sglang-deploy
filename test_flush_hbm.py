"""Offline scheduler and client tests. Run python3 -m unittest -v test_flush_hbm."""
import contextlib
import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import check_hicache_hits as probe
from hbm.hbm_control import _step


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
    def test_probe(self):
        for use_data in (False,True):
            calls = []
            def serve(req, timeout):
                path = req.selector
                calls.append(path)
                if path == '/flush_hbm_cache':
                    self.assertEqual(req.get_method(), "POST")
                    self.assertEqual(req.get_header("Authorization"), "Bearer test")
                    if calls.count(path) == 1:
                        raise urllib.error.HTTPError(req.full_url,409,"busy",{},io.BytesIO(b'{"reason":"busy"}'))
                    return io.BytesIO(b'{"reason":"evicted"}')
                self.assertIsNone(req.get_header("Authorization"))
                if path == '/tokenize':
                    return io.BytesIO(json.dumps(dict(tokens=list(range(4096)))).encode())
                if path == '/server_info':
                    return io.BytesIO(b'{"enable_hierarchical_cache":true,"max_total_num_tokens":294912,"max_req_input_len":69627}')
                self.assertEqual(path,'/generate')
                tokens = json.loads(req.data)["input_ids"]
                n = calls.count(path)
                if n==1:
                    self.prefix = tokens
                    self.assertEqual(len(tokens),3584 if use_data else 4096)
                else:
                    self.assertEqual(tokens[:len(self.prefix)],self.prefix)
                hit = len(self.prefix) if n>1 else 0
                meta = dict(prompt_tokens=len(tokens), completion_tokens=1, cached_tokens=hit,
                            cached_tokens_details=dict(device=hit if n==2 else 0,host=hit if n==3 else 0))
                return io.BytesIO(json.dumps(dict(meta_info=meta)).encode())

            with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, SGLANG_ADMIN_API_KEY="test"), \
                    patch.object(probe.urllib.request,'build_opener',return_value=NS(open=serve)), \
                    patch.object(probe.time,"sleep"),contextlib.redirect_stdout(io.StringIO()) as output:
                path = Path(tmp)/"probe.requests.jsonl"
                path.write_text('{"question":"sample"}\n')
                probe.probe("http://localhost",flush=True,aisbench=path if use_data else None)
                self.assertIn("PASS:",output.getvalue())
                self.assertEqual(calls.count("/generate"),3)
                self.assertEqual(calls.count("/flush_hbm_cache"),2)


if __name__=="__main__":
    unittest.main()

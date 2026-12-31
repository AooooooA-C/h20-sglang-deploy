import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch
from io import StringIO

from aiohttp import web
from aiohttp.test_utils import TestServer

import experiment as exp
from compare import compare, read


class ExperimentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "server.log"
        self.info = dict(tp_size=8, enable_hierarchical_cache=True, hicache_write_policy="write_through",
                         page_size=256, max_total_num_tokens=8192, max_running_requests=8,
                         max_req_input_len=69632, hicache_ratio=4)

    def args(self, tag):
        self.info["served_model_name"] = exp.MODELS[tag]
        self.log.write_text("[TP0 EP0 PID1] V4 paged pool 'deepseek_v4_c1' (layers=1, pages=128)\n"
                            "[TP0 PID1] Allocating kv hierarchical KV host pool: 32768 tokens")
        return exp.options([tag, "--allow-flush", "--quick", "--server-log", str(self.log),
                            "--settle-s", "0"])

    def test_budget(self):
        for tag in exp.MODELS:
            a = self.args(tag)
            self.info["max_total_num_tokens"] = 589824
            a.concurrency, a.input_len = [8], [65536]
            log = self.log.read_text().replace("32768", "3478272").replace("128", "9216")
            plan = exp.capacity_plan(a, self.info, log)
            self.assertEqual(plan["pressure_count"], 10)
            with self.assertRaises(ValueError):
                exp.capacity_plan(a, self.info, log.replace("3478272", "600000").replace("9216", "2304"))

    async def simulate(self, tag, leak=0):
        a = self.args(tag)
        events = []

        async def info(request):
            return web.json_response(self.info)

        async def reset(request):
            events.append("reset")
            return web.Response(text="Cache flushed.")

        async def generate(request):
            body = await request.json()
            n = len(body["input_ids"])
            events.append(n)
            meta = dict(prompt_tokens=n, completion_tokens=1, cached_tokens=0, id="mock")
            if not body["stream"]:
                return web.json_response(dict(meta_info=meta))
            meta.update(cached_tokens=3584, first_token_latency=.1, queue_time=.01, prefill_latency=.08,
                        cached_tokens_details=dict(device=leak, host=3584-leak, storage=0))
            return web.Response(text="data: "+json.dumps(dict(meta_info=meta))+"\n\ndata: [DONE]\n\n")

        app = web.Application()
        app.router.add_get("/server_info", info)
        app.router.add_post("/flush_cache", reset)
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            try:
                return await exp.run(a, str(server.make_url("/")).rstrip("/"), self.root)
            finally:
                self.assertEqual(events, ["reset", 3584, 7936, 7936, 7936, 4096, "reset"])

    async def test_both_models(self):
        for tag in exp.MODELS:
            out = await self.simulate(tag)
            row = read(out)[1][4096, 1]
            self.assertEqual(float(row["dram_ratio"]), .875)
            self.assertEqual(int(row["requests"]), 1)
            self.assertEqual(compare(out, out)[0]["ttft_mean_ms_delta_pct"], 0)

    async def test_mixed_invalid(self):
        with self.assertRaisesRegex(RuntimeError, "Invalid DRAM"):
            await self.simulate("glm53", 256)
        self.assertFalse(list(self.root.rglob("summary.csv")))
        self.assertFalse(json.loads(next(self.root.rglob("requests.jsonl")).read_text())["valid"])

    async def test_six_cases(self):
        a = self.args("glm53")
        a.repeat, a.warmup_batches, a.global_warmup, a.align = 5, 1, True, 256
        specs = [(n, c, "dram", .9, exp.bench.prefix_plan(n, c, .9, 5*c, 256))
                 for n in (4096, 32768, 65536) for c in (1, 8)]
        raw = StringIO()
        prefixes = {}

        async def request(session, body, n, stream, *args):
            ids = json.loads(body)["input_ids"]
            self.assertEqual(len(ids), n)
            if not stream:
                prefixes[ids[0]] = n
                return {"cached_tokens": 0}
            k = prefixes[ids[0]]
            return dict(rid="mock", cached=k, hbm=0, dram=k, storage=0, ttft_ms=1,
                        client_ttft_ms=1, server_ttft_ms=1, queue_time_ms=0, prefill_latency_ms=1)

        with patch.object(exp.bench, "request", request), patch.object(exp.bench, "clear_tiers", AsyncMock()):
            for spec in exp.bench.global_plan(a, specs) + specs:
                global_phase = len(spec[-1]) == 2
                result = await exp.scenario(None, a, dict(pressure_count=1, pressure_len=256),
                                            spec, raw, StringIO(), global_phase=global_phase)
                if not global_phase:
                    self.assertAlmostEqual(result["dram_ratio"], .9, places=3)
        rows = [json.loads(line) for line in raw.getvalue().splitlines()]
        self.assertEqual(sum(not r["warmup"] for r in rows), 135)
        self.assertEqual(len(rows), 164)

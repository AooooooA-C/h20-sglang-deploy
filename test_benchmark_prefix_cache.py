import asyncio
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from benchmark_prefix_cache import priming_policy, options, run, percentile, prefix_plan, cases, result_root


class ResultPathTest(unittest.TestCase):
    def test_result_paths(self):
        args = options(["--base-url", "http://localhost", "--allow-flush"])
        for backend in ("hicache", "lmcache"):
            args.backend = backend
            for model, tag in (("GLM-5.3-Flash", "glm53"), ("DeepSeek-V4.1-Flash", "dsv41")):
                self.assertEqual(result_root(args, {"served_model_name": model}),
                                 Path("results") / tag / backend)
        self.assertEqual(result_root(args, {}), Path("results"))
        args.output_dir = Path("manual")
        self.assertEqual(result_root(args, {"served_model_name": "GLM-5.3-Flash"}), Path("manual"))


class BenchmarkTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.device, self.host = {}, {}
        self.resets = self.evictions = 0
        self.mp_clears = 0
        self.primes = 0
        self.branches = set()
        self.mixed = False
        self.active = self.peak = 0
        self.connections = []
        app = web.Application()
        app.router.add_get("/server_info", self.info)
        app.router.add_post("/flush_cache", self.flush)
        app.router.add_post("/hicache/storage-backend/clear", self.clear_mp)
        app.router.add_post("/flush_hbm_cache", self.flush)
        app.router.add_post("/generate", self.generate)
        self.server = TestServer(app)
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.args = ["--base-url", str(self.server.make_url("/")), "--output-dir", tmp.name,
                     "--num-prompts", "8", "--allow-flush", "--warmup-batches", "0",
                     "--no-global-warmup"]

    async def test_global_warmup(self):
        for self.mp in (False, True):
            before = set(self.out.iterdir())
            args = self.args[:4] + ["--allow-flush", "--repeat", "1",
                                    "--input-len", "4096", "32768"]
            if self.mp:
                args.append("--lmcache-dram-only")
            rows = await run(options(args))
            folder, = set(self.out.iterdir()) - before
            cfg = json.loads((folder / "config.json").read_text())
            self.assertEqual([x["batches"] for x in cfg["global_warmup_plan"]], [1,1,1,1,2,2])
            warm = [json.loads(line) for line in (folder / "global_warmup.jsonl").read_text().splitlines()]
            self.assertEqual(len(warm), 22)
            self.assertTrue(all(r["rid"] == "mock-request" for r in warm))
            self.assertTrue(all(r["warmup"] and r["valid"] for r in warm))
            self.assertEqual(sorted(r["miss"] for r in warm if r["source"] == "hbm"), [256, 512])
            self.assertEqual(sum(r["requests"] for r in rows), 54)
            self.assertEqual(len((folder / "requests.jsonl").read_text().splitlines()), 108)
            self.assertFalse(self.device or self.host)

    async def test_global_failure(self):
        self.mixed = True
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            await run(options(self.args[:4] + ["--allow-flush", "--cache-source", "dram",
                                               "--input-len", "4096", "--concurrency", "1"]))
        folder, = self.out.iterdir()
        self.assertFalse((folder / "summary.csv").exists())
        self.assertFalse(self.device or self.host)

    async def test_pressure_without_patch(self):
        self.missing_patch = True
        self.pressure_sim = True
        self.capacity = 8192
        rows = await run(options(self.args[:4] + ["--allow-flush", "--cache-source", "dram",
            "--input-len", "4096", "--concurrency", "1", "--repeat", "2",
            "--dram-eviction", "pressure", "--server-timing"]))
        result, = rows
        self.assertEqual(result["pressure_requests_per_batch"], 3)
        self.assertEqual(result["requests"], 2)
        self.assertEqual(result["hbm_ratio"], 0)
        self.assertEqual(result["dram_ratio"], result["planned_ratio"])
        self.assertEqual(result["priming_strategy"], "per_batch")
        self.assertEqual(self.primes, (2 + 1 + 2) * 4)
        self.assertEqual(self.evictions, 0)
        self.assertFalse(self.device or self.host)
        self.assertAlmostEqual(result["input_tok_s"] * result["measured_s"], 8192)

    async def test_pressure_residual_hbm_invalid(self):
        self.capacity = 8192
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            await run(options(self.args + ["--cache-source", "dram", "--input-len", "4096",
                "--concurrency", "1", "--dram-eviction", "pressure"]))
        folder, = self.out.iterdir()
        self.assertEqual((folder / "summary.csv").read_text(), "")
        failed = json.loads((folder / "requests.jsonl").read_text())
        self.assertFalse(failed["valid"])
        self.assertEqual(failed["hbm"], failed["prefix_tokens"])
        self.assertFalse(self.device or self.host)

    async def test_flush_comparison(self):
        rows = await run(options(self.args + ["--cache-source", "dram", "--input-len", "4096",
            "--concurrency", "8", "--dram-eviction", "flush"]))
        self.assertEqual(self.evictions, 1)
        self.assertEqual(rows[0]["pressure_tokens_per_batch"], 0)
        self.assertEqual(rows[0]["dram_eviction"], "flush")
        self.assertEqual(rows[0]["hbm_ratio"], 0)

    async def info(self, req):
        mp = getattr(self, "mp", False)
        return web.json_response(dict(enable_hierarchical_cache=not mp, enable_lmcache=mp, max_req_input_len=69632,
                                      page_size=getattr(self, "page_size", 256),
                                      max_total_num_tokens=getattr(self, "capacity", 589824), max_running_requests=8))

    async def clear_mp(self, req):
        self.assertTrue(self.mp)
        self.assertFalse(self.device)
        self.mp_clears += 1
        self.host.clear()
        self.branches.clear()
        return web.Response(text="Hierarchical cache storage backend cleared.\n")

    async def flush(self, req):
        if getattr(self, "reject_admin", False):
            raise web.HTTPUnauthorized()
        key = os.getenv("SGLANG_ADMIN_API_KEY")
        if req.headers.get("Authorization") != ("Bearer " + key if key else None):
            raise web.HTTPForbidden()
        had_device = bool(self.device)
        self.device.clear()
        if req.path == "/flush_cache":
            self.resets += 1
            if getattr(self, "mp", False):
                return web.Response(text="Cache flushed.\n")
            self.host.clear()
            self.branches.clear()
            return web.Response(text="Cache flushed.\n")
        if getattr(self, "missing_patch", False):
            raise web.HTTPNotFound()
        if not had_device:
            return web.json_response(dict(reason="empty", unbacked_tokens=0))
        self.evictions += 1
        return web.json_response(dict(reason="evicted", unbacked_tokens=0))

    async def generate(self, req):
        self.connections.append(req.transport)
        obj = await req.json()
        ids = obj["input_ids"]
        key = tuple(ids[:32])
        meta = dict(prompt_tokens=len(ids), completion_tokens=1)
        if not obj["stream"]:
            self.primes += 1
            self.assertNotIn(key, self.host)
            meta["cached_tokens"] = 0
            if getattr(self, "pressure_sim", False):
                while sum(map(len, self.device.values())) + len(ids) > self.capacity:
                    self.device.pop(next(iter(self.device)))
            self.device[key] = self.host[key] = ids
            return web.json_response({"meta_info": meta})
        self.active += 1
        self.peak = max(self.peak, self.active)
        if getattr(self, "wave_ready", None) is not None:
            if self.active == 8:
                self.wave_ready.set()
            await asyncio.wait_for(self.wave_ready.wait(), timeout=10)
        await asyncio.sleep(.002)
        self.active -= 1
        prefix = self.host.get(key, [])
        if ids[:len(prefix)] != prefix:
            raise web.HTTPBadRequest()
        k = len(prefix)
        device = k if key in self.device else int(self.mixed and k > 0)
        meta.update(id="mock-request", cached_tokens=k, cached_tokens_details=dict(device=device, host=k-device))
        if getattr(self, "timed", False):
            meta.update(first_token_latency=.125, prefill_latency=.1, queue_time=0.)
        if getattr(self, "mp", False):
            meta["cached_tokens_details"] = dict(device=device, host=0, storage=k-device, storage_backend="LMCache")
        if k:
            # A reused suffix would hit more than the intended prefix.
            branch = (key, ids[k])
            if branch in self.branches:
                meta["cached_tokens"] = len(ids)
                meta["cached_tokens_details"] = dict(device=len(ids), host=0)
            self.branches.add(branch)
        self.device[key] = self.host[key] = prefix or ids
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(req)
        await response.write(b'data: {"meta_info":{"completion_tokens":0}}\n\n')
        data = json.dumps({"meta_info": meta}).encode()
        await response.write(b"data: " + data + b"\n\n")
        await response.write(b"data: [DONE]\n\n")
        return response

    async def test_eight_concurrent_requests(self):
        # Hold replies until all clients arrive. New TCP connections can take
        # longer to establish than the mock server's 2 ms processing time.
        self.wave_ready = asyncio.Event()
        await run(options(self.args + ["--input-len", "4096", "--concurrency", "8",
                                       "--cache-source", "cold"]))
        self.assertEqual(self.peak, 8)

    async def test_connection_reuse(self):
        for keep_alive in (False, True):
            with self.subTest(keep_alive=keep_alive):
                self.connections.clear()
                before = set(self.out.iterdir())
                args = self.args + ["--input-len", "4096", "--concurrency", "1",
                                    "--cache-source", "cold"]
                if keep_alive:
                    args.append("--keep-alive")
                await run(options(args))
                self.assertEqual(len(self.connections), 8)
                self.assertEqual(len(set(self.connections)), 1 if keep_alive else 8)
                folder, = set(self.out.iterdir()) - before
                config = json.loads((folder / "config.json").read_text())
                self.assertIs(config["keep_alive"], keep_alive)

    @patch.dict(os.environ, SGLANG_ADMIN_API_KEY="")
    async def test_matrix(self):
        with contextlib.redirect_stdout(io.StringIO()):
            rows = await run(options(self.args))
        self.assertEqual((len(rows), self.resets, self.evictions), (18, 13, 27))
        self.assertLessEqual(self.peak, 8)
        self.assertFalse(self.device or self.host)
        folder = next(self.out.iterdir())
        self.assertEqual(json.loads((folder/"summary.json").read_text()), rows)
        self.assertEqual(len((folder/"summary.csv").read_text().splitlines()), 19)
        for row in rows:
            self.assertEqual(row["requests"], 8)
            self.assertAlmostEqual(row["req_s"]*row["measured_s"], 8)
            self.assertGreater(row["ttft_mean_ms"], 0)
            for tier in ["hbm", "dram"]:
                expected = row["prefix_tokens"]/row["input_len"] if row["source"] == tier else 0
                self.assertEqual(row[tier+"_ratio"], expected)

    @patch.dict(os.environ, SGLANG_ADMIN_API_KEY="testing")
    async def test_wrong_source(self):
        self.mixed = True
        with self.assertRaisesRegex(RuntimeError, "Expected .HBM"):
            await run(options(self.args + ["--input-len", "4096", "--cache-source", "dram"]))
        folder = next(self.out.iterdir())
        self.assertFalse(json.loads((folder/"requests.jsonl").read_text())["valid"])
        self.assertFalse((folder/"summary.json").exists())
        self.assertFalse(self.device or self.host)

    @patch.dict(os.environ, SGLANG_ADMIN_API_KEY="testing")
    async def test_timing(self):
        self.timed = True
        args = self.args + ["--server-timing", "--input-len", "4096", "--concurrency", "8"]
        rows = await run(options(args))
        self.assertEqual(len(rows), 3)
        for r in rows:
            self.assertEqual(r["client_ttft_mean_ms"], r["ttft_mean_ms"])
            self.assertEqual(r["server_ttft_p95_ms"], 125.)
            self.assertEqual(r["prefill_latency_mean_ms"], 100.)
            self.assertEqual(r["queue_time_count"], 8)
            self.assertEqual(r["queue_time_mean_ms"], 0.)
            self.assertAlmostEqual(r["total_tok_s"], 4097*r["req_s"])
        raw = json.loads(next(self.out.glob("*/requests.jsonl")).read_text().splitlines()[0])
        self.assertEqual(raw["server_ttft_ms"], 125.)

    async def test_missing_timing(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            rows = await run(options(self.args + ["--server-timing", "--input-len", "4096",
                                                 "--concurrency", "1", "--cache-source", "cold"]))
        self.assertIn("WARNING: server_ttft", output.getvalue())
        self.assertIsNone(rows[0]["server_ttft_mean_ms"])
        self.assertEqual(rows[0]["queue_time_count"], 0)

    async def test_lmcache_persistent_daemon(self):
        self.mp = self.missing_patch = True
        args = self.args + ["--input-len", "4096"]
        with self.assertRaisesRegex(ValueError, "lmcache-dram-only"):
            await run(options(args))
        self.assertEqual(self.resets, 0)
        for _ in range(2):
            rows = await run(options(args + ["--lmcache-dram-only"]))
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[-1]["backend"], "lmcache")
            self.assertGreater(rows[-1]["dram_ratio"], .85)
        self.assertEqual(self.evictions, 0)
        self.assertEqual(self.mp_clears, 10)
        self.assertFalse(self.device or self.host)

    async def test_partial_and_warmup(self):
        rows = await run(options(self.args + ["--input-len", "4096", "--concurrency", "8",
                                            "--num-prompts", "9", "--cache-source", "hbm",
                                            "--warmup-batches", "1"]))
        self.assertEqual(rows[0]["last_batch"], 1)
        self.assertEqual(rows[0]["requests"], 9)
        self.assertEqual(rows[0]["hbm_ratio"], 130/144)
        self.assertEqual(percentile([1, 3], .5), 2)

    async def test_unauthorized(self):
        self.reject_admin = True
        with self.assertRaisesRegex(RuntimeError, "401.*SGLANG_ADMIN_API_KEY"):
            await run(options(self.args))
        self.assertEqual((self.resets, self.peak), (0, 0))
        self.assertFalse(list(self.out.iterdir()))

    async def test_missing_patch(self):
        self.missing_patch = True
        with self.assertRaisesRegex(RuntimeError, "patch_hbm.sh"):
            await run(options(self.args))
        self.assertFalse(list(self.out.iterdir()))
        self.assertEqual(self.peak, 0)

    async def test_server_alignment(self):
        self.page_size = 64
        args = self.args + ["--input-len", "4096", "--concurrency", "1", "--cache-source", "hbm"]
        with self.assertRaisesRegex(ValueError, "page_size"):
            await run(options(args + ["--align", "32"]))
        self.assertEqual(self.resets, 0)
        rows = await run(options(args))
        self.assertEqual(rows[0]["prefix_tokens"], 461*64/8)

    def test_default_plan(self):
        opts = options(self.args[:4] + ["--allow-flush", "--align", "256"])
        plan = list(cases(opts))
        self.assertEqual(len(plan), 18)
        self.assertEqual(sum(len(p) for *_, p in plan), 405)
        for n, c, source, r, p in plan:
            self.assertEqual(len(p), 5*c)
            self.assertAlmostEqual(sum(k for k, _ in p)/(n*len(p)), r)
            if source != "cold":
                for i in range(0, len(p), c):
                    self.assertEqual(len(set(p[i:i+c])), c)
                self.assertTrue(all(k % 256 == 0 and 0 < k < n for k, _ in p))
        lengths = [k for k, _ in prefix_plan(4096, 8, .9, 104, 256)]
        self.assertEqual((lengths.count(3584), lengths.count(3840)), (62, 42))

    def test_capacity_policy(self):
        opts = options(self.args[:4] + ["--allow-flush", "--align", "256"])
        hbm = [spec for spec in cases(opts) if spec[2] == "hbm"]
        self.assertEqual([spec[:2] for spec in hbm
                          if priming_policy(spec, 1, 589824, 256)[0] == "per_batch"],
                         [(65536, 8)])
        spec = hbm[-1]
        self.assertEqual(spec[-1][23], (59136, 3))
        self.assertEqual(priming_policy(spec, 1, 589824, 256)[1], 845568 + 8*256)
        self.assertEqual(priming_policy(spec, 1, 900000, 256)[0], "shared")
        self.assertEqual(priming_policy(spec, 0, 800000, 256)[0], "shared")
        self.assertEqual(priming_policy(spec, 1, 800000, 256)[0], "per_batch")

    async def test_capacity_isolation(self):
        self.capacity = 589824
        args = self.args[:4] + ["--allow-flush", "--input-len", "65536",
                                "--concurrency", "8", "--cache-source", "hbm", "dram"]
        hbm, dram = await run(options(args))
        samples = [json.loads(line) for line in next(self.out.glob("*/requests.jsonl")).read_text().splitlines()]
        sample = next(row for row in samples if row["source"] == "hbm" and row["index"] == 23)
        self.assertEqual((sample["hbm"], sample["dram"]), (59136, 0))
        self.assertEqual((hbm["priming_strategy"], hbm["primed_groups"]), ("per_batch", 48))
        self.assertEqual((hbm["requests"], hbm["hbm_ratio"]), (40, .9))
        self.assertEqual((dram["priming_strategy"], dram["primed_groups"]), ("shared", 9))
        self.assertFalse(dram["reused_hbm_plan"])
        self.assertEqual(dram["dram_ratio"], .9)
        self.assertEqual(self.resets, 8)
        self.assertFalse(self.device or self.host)

    async def test_partial_capacity_lmcache(self):
        self.mp = self.missing_patch = True
        self.capacity = 33000
        args = self.args + ["--input-len", "4096", "--concurrency", "8",
                            "--num-prompts", "17", "--cache-source", "hbm", "dram",
                            "--lmcache-dram-only"]
        hbm, dram = await run(options(args))
        for row in (hbm, dram):
            self.assertEqual((row["priming_strategy"], row["primed_groups"]), ("per_batch", 17))
            self.assertEqual(row["last_batch"], 1)
            self.assertAlmostEqual(row[row["source"] + "_ratio"], row["planned_ratio"])
        self.assertFalse(self.device or self.host)

    async def test_paired_reuse(self):
        args = self.args[:4] + ["--input-len", "4096", "--allow-flush", "--no-global-warmup"]
        rows = await run(options(args))
        self.assertEqual((self.resets, self.primes, self.evictions), (5, 11, 12))
        self.assertFalse(list(self.out.glob("*/global_warmup.jsonl")))
        self.assertEqual([r["requests"] for r in rows], [5]*3 + [40]*3)
        for row in rows:
            self.assertEqual(row["batches"], 5)
            self.assertEqual(row["reused_hbm_plan"], row["source"] == "dram")
            self.assertEqual(row["hbm_ratio"] + row["dram_ratio"], row["target_ratio"])
        raw = next(self.out.glob("*/requests.jsonl")).read_text().splitlines()
        self.assertEqual(len(raw), 162)
        self.assertTrue(all(json.loads(line)["valid"] for line in raw))

    async def test_dram_standalone(self):
        args = self.args[:4] + ["--allow-flush", "--input-len", "4096", "--concurrency", "8",
                               "--cache-source", "dram", "--repeat", "2"]
        rows = await run(options(args))
        self.assertEqual((self.resets, self.evictions), (2, 3))
        self.assertEqual(self.primes, rows[0]["primed_groups"])
        self.assertEqual(rows[0]["requests"], 16)
        self.assertFalse(rows[0]["reused_hbm_plan"])
        self.assertEqual(rows[0]["dram_ratio"], 230/256)

    async def test_preflight(self):
        with self.assertRaisesRegex(ValueError, "max-running-requests"):
            await run(options(self.args + ["--concurrency", "9", "--num-prompts", "9",
                                           "--input-len", "4096", "--cache-source", "cold"]))
        self.assertEqual(self.resets, 0)

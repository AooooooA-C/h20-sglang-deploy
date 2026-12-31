"""Build a private, disposable PYTHONPATH overlay. Never edit site-packages."""
import argparse
import importlib.util
import json
from importlib.metadata import version
from pathlib import Path
import shutil
import tempfile

REQ = '''class FlushHbmReqInput(BaseReq, kw_only=True):
    pass


class FlushHbmReqOutput(BaseReq, kw_only=True):
    status: int
    payload: str


'''
HANDLER = '''    def flush_hbm_cache_wrapped(self, recv_req: FlushHbmReqInput):
        from sglang.srt.managers.hbm_control import handle

        return handle(self)

'''
CLIENT = '''    async def flush_hbm_cache(self: TokenizerManager) -> FlushHbmReqOutput:
        self.auto_create_handle_loop()
        replies = await self.flush_hbm_cache_communicator(FlushHbmReqInput())
        return replies[0]

'''
ROUTE = '''@app.post("/flush_hbm_cache")
async def flush_hbm_cache():
    ret = await _global_state.tokenizer_manager.flush_hbm_cache()
    return Response(content=ret.payload, status_code=ret.status, media_type="application/json")


'''
IMPORTS = '    FlushHbmReqInput,\n    FlushHbmReqOutput,\n'
EDITS = {
    "managers/io_struct.py": [("class ClearHiCacheReqInput(BaseReq, kw_only=True):", REQ)],
    "managers/scheduler.py": [
        ("    ClearHiCacheReqInput,\n", IMPORTS),
        ("                (ClearHiCacheReqInput, self.clear_hicache_storage_wrapped),",
         "                (FlushHbmReqInput, self.flush_hbm_cache_wrapped),\n"),
        ("    def clear_hicache_storage_wrapped(", HANDLER)],
    "managers/tokenizer_control_mixin.py": [
        ("    ClearHiCacheReqInput,\n", IMPORTS),
        ('    ("clear_hicache_storage", ClearHiCacheReqOutput),',
         '    ("flush_hbm_cache", FlushHbmReqOutput),\n'),
        ("    async def clear_hicache_storage(", CLIENT)],
    "entrypoints/http_server.py": [
        ('@app.api_route("/flush_cache", methods=["GET", "POST"])', ROUTE)],
    "utils/auth_levels.json": [
        ('  "/flush_cache": "admin_optional",', '  "/flush_hbm_cache": "admin_optional",\n')],
    "mem_cache/unified_radix_cache.py": [
        ("        if self.metrics_collector is None or dropped_tokens <= 0:",
         '        if hasattr(self, "_hbm_probe_dropped"):\n'
         '            self._hbm_probe_dropped += int(dropped_tokens)\n')],
}


SCHEDULE = "managers/schedule_batch.py"
HIT_ANCHOR = "                    req._cache_breakdown_computed = True\n"
HIT_LOG = '''                    if get_parallel().tp_rank == 0:
                        logger.info(
                            "[CacheHit] rid=%r prompt_tokens=%d "
                            "req.prefix_len=%d req.host_hit_length=%d "
                            "req.host_loaded_length=%d req.mamba_host_hit_length=%d "
                            "req.cached_tokens_device=%d req.cached_tokens_host=%d "
                            "req.cached_tokens_storage=%d mixed_hbm_dram=%s",
                            req.rid, len(req.origin_input_ids),
                            req.prefix_len, req.host_hit_length,
                            req.host_loaded_length, req.mamba_host_hit_length,
                            req.cached_tokens_device, req.cached_tokens_host,
                            req.cached_tokens_storage,
                            req.cached_tokens_device > 0 and req.cached_tokens_host > 0,
                        )
'''


def add_hit_log(text):
    if text.count(HIT_ANCHOR) != 1 or "[CacheHit]" in text:
        raise ValueError("Unexpected SGLang cache breakdown code. Refusing duplicate or ambiguous logging.")
    result = text.replace(HIT_ANCHOR, HIT_ANCHOR + HIT_LOG)
    compile(result, SCHEDULE, "exec")
    return result


def build(package, parent=None, *, check_only=False, log_hits=False, log_only=False):
    src = package.resolve() / "srt"
    output = {}
    for path, edits in ({} if log_only else EDITS).items():
        text = (src/path).read_text(encoding="utf-8")
        if "FlushHbmReq" in text or "flush_hbm_cache" in text or "_hbm_probe_dropped" in text:
            raise ValueError(f"Already patched: {path}")
        for anchor, insertion in edits:
            if text.count(anchor) != 1:
                raise ValueError(f"Expected SGLang v1.0.0 source: {path}: {anchor!r}")
            text = text.replace(anchor, insertion + anchor)
        if path.endswith(".json"):
            if json.loads(text)["/flush_hbm_cache"] != "admin_optional":
                raise ValueError("Unexpected HBM route policy")
        else:
            compile(text, path, "exec")
        output[path] = text
    if not log_only:
        output["managers/hbm_control.py"] = Path(__file__).with_name("hbm_control.py").read_text(encoding="utf-8")
        compile(output["managers/hbm_control.py"], "hbm_control.py", "exec")
    if log_hits or log_only:
        output[SCHEDULE] = add_hit_log((src/SCHEDULE).read_text(encoding="utf-8"))
    if check_only:
        return output
    dest = Path(tempfile.mkdtemp(prefix="sglang-hbm-", dir=parent)).resolve()
    try:
        base = dest/"sglang"/"srt"
        for path, content in output.items():
            target = base/path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        # Copy package initializers, link untouched files and subtrees.
        for target in [base.parent, base] + sorted({(base/path).parent for path in output}):
            original = package.resolve()/target.relative_to(base.parent)
            for f in original.iterdir():
                if f.name == "__pycache__" or (target/f.name).exists():
                    continue
                if f.name == "__init__.py":
                    shutil.copyfile(f, target/f.name)
                else:
                    (target/f.name).symlink_to(f, target_is_directory=f.is_dir())
    except BaseException:
        shutil.rmtree(dest)
        raise
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-hits", action="store_true", help="Add TP0 request counters to the HBM overlay")
    parser.add_argument("--log-only", action="store_true", help="Keep existing HBM installation unchanged")
    parser.add_argument("--check-source", type=Path, help="Check a v1.0.0 python/sglang tree offline")
    args = parser.parse_args()
    if args.check_source:
        files = build(args.check_source, check_only=True, log_hits=args.log_hits, log_only=args.log_only)
        print("SGLang source check passed:", *files)
    else:
        if version("sglang").split("+")[0] != "1.0.0":
            raise SystemExit("Requires SGLang v1.0.0")
        print(build(Path(importlib.util.find_spec("sglang").origin).parent,
                    log_hits=args.log_hits, log_only=args.log_only))

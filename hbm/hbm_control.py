"""Scheduler-side HBM eviction for SGLang 1.0.0 GLM / DeepSeek HiCache, one DP/PP group."""
import logging

log = logging.getLogger(__name__)


def _snapshot(cache, state_pool):
    windows = list(cache._window_sub_pools_by_slot().values()) if state_pool is None else []
    if state_pool is None and not windows:
        raise ValueError("Missing window pools")
    return {
        "windows": {name: int(cache.window_evictable_size(name)) for name in windows},
        "protected_windows": sum(int(cache.window_protected_size(name)) for name in windows),
        "device_tokens": int(cache.full_evictable_size()),
        "device_states": int(cache.mamba_evictable_size()) if state_pool is not None else 0,
        "protected_tokens": int(cache.full_protected_size()),
        "protected_states": int(cache.mamba_protected_size()) if state_pool is not None else 0,
        "host_free_tokens": int(cache.cache_controller.mem_pool_host.available_size()),
        "host_free_states": int(state_pool.available_size()) if state_pool is not None else 0,
    }


def _step(scheduler, gather, params_cls, state_name):
    # All TP ranks enter both decisions together. Never evict on one rank
    # while another still has running work or outstanding D2H copies.
    cache = scheduler.tree_cache
    try:
        if not scheduler.is_fully_idle() or scheduler.flush_wrapper._pending is not None:
            local = (409, "busy", {})
        else:
            state_pool = cache.host_pool_group.get_pool(state_name) if state_name is not None else None
            before = _snapshot(cache, state_pool)
            if before["protected_tokens"] or before["protected_states"] or before["protected_windows"]:
                local = (409, "protected", before)
            else:
                local = (200, "ready", before)
    except Exception:
        log.exception("HBM flush preflight failed")
        local = (500, "preflight_failed", {})
    votes = gather(local)
    for status, reason, data in votes:
        if status != 200:
            return status, {"reason": reason, "before": data, "mutated": False}
    if any(v != votes[0] for v in votes):
        return 409, {"reason": "rank_mismatch", "mutated": False}
    before = votes[0][2]
    try:
        # Normal eviction handles associated indexer and state references.
        # Do not reset the radix tree, allocator, or host pools.
        cache._hbm_probe_dropped = 0
        try:
            if before["device_tokens"] or before["device_states"] or any(before["windows"].values()):
                cache.evict(params_cls(num_tokens=before["device_tokens"],
                                       mamba_num=before["device_states"],
                                       window_num_tokens=before["windows"]))
            dropped = cache._hbm_probe_dropped
        finally:
            del cache._hbm_probe_dropped
        after = _snapshot(cache, state_pool)
        local = (after, dropped)
    except Exception:
        log.exception("HBM eviction failed; check the worker logs")
        local = (None, None)
    results = gather(local)
    after, dropped = results[0]
    report = {"before": before, "after": after, "tp_ranks": len(results),
              "unbacked_tokens": dropped}
    if any(r != results[0] for r in results) or after is None:
        return 500, dict(report, reason="rank_mismatch_or_eviction_error")
    if any(after[k] != before[k] for k in ("host_free_tokens", "host_free_states")):
        return 500, dict(report, reason="host_pool_changed")
    if dropped or any(after["windows"].values()) or after["protected_windows"] or any(after[k] for k in ("device_tokens", "device_states",
                                         "protected_tokens", "protected_states")):
        return 422, dict(report, reason="unbacked_or_remaining_entries")
    return 200, dict(report, reason="evicted" if before["device_tokens"] or
                     before["device_states"] else "empty")


def handle(scheduler):
    import json
    import torch.distributed as dist
    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.managers.io_struct import FlushHbmReqOutput
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    from sglang.srt.mem_cache.hicache_storage import PoolName
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    parallel = get_parallel()
    cache = scheduler.tree_cache
    group = scheduler.tp_cpu_group

    def gather(value):
        if parallel.tp_size == 1:
            return [value]
        items = [None] * dist.get_world_size(group)
        dist.all_gather_object(items, value, group=group)
        return items

    # Only local, static, cache-mode write-through FULL with either Mamba or sliding windows.
    if (parallel.pp_size != 1 or parallel.num_dp_ranks != 1
            or scheduler.disaggregation_mode != DisaggregationMode.NULL
            or not scheduler.enable_hierarchical_cache
            or not isinstance(cache, UnifiedRadixCache)
            or cache.disable or cache.linker is not None or cache.enable_storage
            or cache.host_memory_mode != "cache" or cache.cache_controller is None
            or cache.cache_controller.write_policy != "write_through"
            or bool(cache.is_mamba_enabled) == bool(cache.supports_swa())
            or cache.host_pool_group is None):
        status, report = 400, {"reason": "unsupported_cache_or_topology"}
    else:
        status, report = _step(scheduler, gather, EvictParams, PoolName.MAMBA if cache.is_mamba_enabled else None)
    return FlushHbmReqOutput(status=status, payload=json.dumps(report))

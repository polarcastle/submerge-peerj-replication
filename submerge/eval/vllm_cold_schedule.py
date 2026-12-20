"""Explicit cold-cohort admission for the controlled vLLM prototype."""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

from ..serving.schema import token_ids_sha256


def cold_cohort_map(path) -> dict[str, str]:
    counts = Counter()
    cohorts = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("expected_path") != "submerge":
                continue
            digest = token_ids_sha256(row["prompt_token_ids"])
            cohort = row["cohort_id"]
            if digest in cohorts and cohorts[digest] != cohort:
                raise ValueError("identical prompt tokens map to different cold cohorts")
            cohorts[digest] = cohort
            counts[cohort] += 1
    if not cohorts or any(count != 2 for count in counts.values()):
        raise ValueError("each frozen cold cohort must contain exactly two requests")
    return cohorts


def install_cold_cohort_schedule(debug_write=None) -> None:
    if os.environ.get("SUBMERGE_COLD_COHORT") != "1":
        return
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.scheduler import Scheduler
    if getattr(Scheduler, "_submerge_cold_schedule_installed", False):
        return
    armed = os.environ.get("SUBMERGE_SHADOW_ARMED_FILE")
    workload = os.environ.get("SUBMERGE_COLD_WORKLOAD")
    if not armed or not workload:
        raise RuntimeError("cold-cohort scheduling requires armed-file and frozen-workload paths")
    cohorts = cold_cohort_map(workload)
    original = Scheduler.schedule

    def cold_schedule(scheduler, *args, **kwargs):
        if os.environ.get("SUBMERGE_COLD_COHORT") != "1" or not Path(armed).is_file():
            return original(scheduler, *args, **kwargs)
        waiting = list(scheduler.waiting)
        pending = [cohorts[token_ids_sha256(request.prompt_token_ids)]
                   for request in waiting
                   if token_ids_sha256(request.prompt_token_ids) in cohorts]
        if not pending:
            return original(scheduler, *args, **kwargs)
        counts = Counter(pending)
        complete = any(count == 2 for count in counts.values())
        signature = (len(scheduler.running), tuple(sorted(counts.items())), complete)
        if debug_write is not None and getattr(scheduler, "_submerge_cold_last_log", None) != signature:
            debug_write({"event": "cold_cohort_barrier", "running": len(scheduler.running),
                         "waiting_cold_by_cohort": dict(counts),
                         "complete_pair_present": complete,
                         "max_num_scheduled_tokens": scheduler.max_num_scheduled_tokens,
                         "max_num_batched_tokens": scheduler.scheduler_config.max_num_batched_tokens,
                         "max_num_active_reqs": scheduler.max_num_active_reqs,
                         "max_num_seqs": scheduler.scheduler_config.max_num_seqs,
                         "waiting_request_ids": [request.request_id for request in waiting]})
            scheduler._submerge_cold_last_log = signature
        if scheduler.running and not complete:
            raise RuntimeError("cold cohort was split after admission")
        if not complete:
            return SchedulerOutput.make_empty()
        if debug_write is not None and not getattr(scheduler, "_submerge_allocation_traced", False):
            original_allocate = scheduler.kv_cache_manager.allocate_slots
            original_ready = scheduler._handle_blocked_waiting_request

            def traced_allocate(request, num_tokens, *args, **kwargs):
                allocation = original_allocate(request, num_tokens, *args, **kwargs)
                debug_write({"event": "cold_allocation", "request_id": request.request_id,
                             "request_tokens": request.num_tokens,
                             "computed_tokens": request.num_computed_tokens,
                             "num_tokens": num_tokens,
                             "new_local_computed_tokens": kwargs.get("num_new_computed_tokens"),
                             "allocation_failed": allocation is None})
                return allocation

            def traced_ready(request):
                ready = original_ready(request)
                debug_write({"event": "cold_ready_check", "request_id": request.request_id,
                             "ready": bool(ready), "status": str(request.status)})
                return ready

            scheduler.kv_cache_manager.allocate_slots = traced_allocate
            scheduler._handle_blocked_waiting_request = traced_ready
            scheduler._submerge_allocation_traced = True
        result = original(scheduler, *args, **kwargs)
        if debug_write is not None:
            debug_write({"event": "cold_cohort_admission", "waiting_cold_by_cohort": dict(counts),
                         "new_request_ids": [request.req_id for request in result.scheduled_new_reqs],
                         "cached_request_ids": list(result.scheduled_cached_reqs.req_ids)})
        return result

    Scheduler.schedule = cold_schedule
    Scheduler._submerge_cold_schedule_installed = True
    Scheduler._submerge_original_schedule_for_cold = original

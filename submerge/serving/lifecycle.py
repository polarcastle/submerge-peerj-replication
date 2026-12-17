"""E14 控制面生命周期实验：静态、周期重建与事件驱动 VDC。"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass

from .state_pool import StateLease, StatePool

ARMS = ("S0_static", "S1_periodic", "S2_vdc", "S3_vdc_planner")


@dataclass(frozen=True)
class LifecycleConfig:
    period_s: float = 2.0
    basis_bytes: int = 1024
    master_bytes: int = 2048
    member_bytes: int = 4096
    planner_dwell_s: float = 10.0
    rebuild_cost_s: float = 0.005
    drain_cost_s: float = 0.005


class LifecycleExperiment:
    def __init__(self, arm: str, config: LifecycleConfig | None = None):
        if arm not in ARMS:
            raise ValueError(f"unknown lifecycle arm: {arm}")
        self.arm = arm
        self.config = config or LifecycleConfig()
        self.pool = StatePool()
        self.cohorts: dict[str, dict] = {}
        self.leases: dict[tuple[str, str], StateLease] = {}
        self.released_leases: list[tuple[StateLease, str]] = []
        self.external_bytes: dict[str, int] = {}
        self.snapshots: dict[tuple[str, int], dict] = {}
        self.logical_time = 0.0
        self.periodic_elapsed = 0.0
        self.resident_bytes_s = 0.0
        self.events: list[dict] = []
        self.version_creations = 0
        self.switch_completions = 0
        self.switch_failures = 0
        self.recoveries = 0
        self.planner_skips = 0
        self.double_version_peak_bytes = 0
        self.release_latencies_ms: list[float] = []

    def _state_bytes(self, members: set[str]) -> int:
        cfg = self.config
        return cfg.basis_bytes + cfg.master_bytes + cfg.member_bytes * len(members)

    def _cohort_bytes(self, cohort_id: str) -> int:
        cohort = self.cohorts.get(cohort_id)
        if cohort is None:
            return 0
        return self.pool.stats(cohort["handle"])["bytes"] + self.external_bytes[cohort_id]

    def _total_bytes(self) -> int:
        return self.pool.stats()["bytes"] + sum(self.external_bytes.values())

    def _log(self, cohort_id: str, action: str, started: float, **details) -> None:
        cohort = self.cohorts.get(cohort_id)
        stats = self.pool.stats()
        has_double_version = any(self.pool.stats(c["handle"])["versions"] > 1
                                 for c in self.cohorts.values())
        if has_double_version:
            self.double_version_peak_bytes = max(self.double_version_peak_bytes,
                                                self._total_bytes())
        stale = bool(cohort and cohort["included_master"] not in cohort["members"])
        self.events.append({
            "event_index": len(self.events), "logical_time_s": self.logical_time,
            "wall_time_ms": (time.perf_counter() - started) * 1000,
            "arm": self.arm, "cohort_id": cohort_id, "action": action,
            "version": cohort["current_version"] if cohort else None,
            "active_versions": stats["versions"], "references": stats["references"],
            "resident_bytes": self._total_bytes(),
            "external_bytes": sum(self.external_bytes.values()),
            "stale_master": stale, "details": details,
        })

    def join(self, cohort_id: str, request_id: str, *, auto: bool = True,
             compatibility_key: str = "tenant_public/default") -> None:
        started = time.perf_counter()
        if (cohort_id, request_id) in self.leases:
            raise ValueError(f"duplicate member: {cohort_id}/{request_id}")
        if cohort_id not in self.cohorts:
            handle = f"{cohort_id}_state"
            value = {"compatibility_key": compatibility_key, "master_id": request_id,
                     "members": [request_id], "basis_version": 1}
            self.pool.register(compatibility_key, value, self._state_bytes({request_id}),
                               state_handle=handle)
            self.cohorts[cohort_id] = {
                "handle": handle, "compatibility_key": compatibility_key,
                "master_id": request_id, "included_master": request_id,
                "members": {request_id}, "included_members": {request_id},
                "member_sizes": {request_id: self.config.member_bytes},
                "current_version": 1, "pending_version": None,
            }
            self.external_bytes[cohort_id] = 0
            self.snapshots[(handle, 1)] = copy.deepcopy(value)
        else:
            cohort = self.cohorts[cohort_id]
            if request_id in cohort["members"]:
                raise ValueError(f"duplicate cohort member: {request_id}")
            if compatibility_key != cohort["compatibility_key"]:
                raise PermissionError("cohort compatibility domain mismatch")
            cohort["members"].add(request_id)
            cohort["member_sizes"][request_id] = self.config.member_bytes
            self.external_bytes[cohort_id] += self.config.member_bytes
        cohort = self.cohorts[cohort_id]
        lease = self.pool.acquire(request_id, cohort["handle"], compatibility_key=compatibility_key)
        self.leases[(cohort_id, request_id)] = lease
        if auto:
            self._request_rebuild(cohort_id, "join")
        self._log(cohort_id, "join", started, request_id=request_id)

    def _request_rebuild(self, cohort_id: str, reason: str) -> bool:
        cohort = self.cohorts.get(cohort_id)
        if cohort is None or not cohort["members"]:
            return False
        if cohort["pending_version"] is not None:
            return self._rebuild(cohort_id, "failure_recovery")
        if self.arm in ("S2_vdc", "S3_vdc_planner") and reason == "master_leave":
            return self._rebuild(cohort_id, reason)
        if self.arm == "S2_vdc":
            return self._rebuild(cohort_id, reason)
        if self.arm != "S3_vdc_planner":
            return False
        current = self._cohort_bytes(cohort_id)
        rebuilt = self._state_bytes(cohort["members"])
        benefit = (current - rebuilt) * self.config.planner_dwell_s
        cost = rebuilt * (self.config.rebuild_cost_s + self.config.drain_cost_s)
        if benefit > cost:
            return self._rebuild(cohort_id, reason)
        self.planner_skips += 1
        self._log(cohort_id, "planner_skip", time.perf_counter(), reason=reason,
                  expected_benefit_bytes_s=benefit, estimated_cost_bytes_s=cost)
        return False

    def _rebuild(self, cohort_id: str, reason: str, fail_after_create: bool = False) -> bool:
        started = time.perf_counter()
        cohort = self.cohorts[cohort_id]
        members = set(cohort["members"])
        if not members:
            return False
        master = cohort["master_id"] if cohort["master_id"] in members else sorted(members)[0]
        recovering = cohort["pending_version"] is not None
        if recovering:
            version = cohort["pending_version"]
        else:
            value = {"compatibility_key": cohort["compatibility_key"], "master_id": master,
                     "members": sorted(members), "basis_version": cohort["current_version"] + 1}
            version = self.pool.create_version(cohort["handle"], value, self._state_bytes(members))
            cohort["pending_version"] = version
            self.snapshots[(cohort["handle"], version)] = copy.deepcopy(value)
            self.version_creations += 1
            self.double_version_peak_bytes = max(self.double_version_peak_bytes,
                                                self._total_bytes())
        if fail_after_create:
            self.switch_failures += 1
            self._log(cohort_id, "switch_failed_draining", started, reason=reason,
                      pending_version=version)
            return False
        new_leases = {}
        for request_id in sorted(members):
            new_leases[(cohort_id, request_id)] = self.pool.acquire(
                request_id, cohort["handle"], version, cohort["compatibility_key"])
        self.double_version_peak_bytes = max(self.double_version_peak_bytes,
                                            self._total_bytes())
        for key, lease in list(self.leases.items()):
            if key[0] == cohort_id:
                self.pool.release(lease)
                self.released_leases.append((lease, cohort["compatibility_key"]))
                del self.leases[key]
        self.leases.update(new_leases)
        cohort.update({"master_id": master, "included_master": master,
                       "included_members": members, "current_version": version,
                       "pending_version": None})
        self.external_bytes[cohort_id] = 0
        self.switch_completions += 1
        if recovering:
            self.recoveries += 1
        self._log(cohort_id, "switch_complete", started, reason=reason,
                  recovered=recovering, version=version)
        return True

    def leave(self, cohort_id: str, request_id: str, *, auto: bool = True) -> None:
        started = time.perf_counter()
        cohort = self.cohorts[cohort_id]
        lease = self.leases.pop((cohort_id, request_id))
        self.pool.release(lease)
        self.released_leases.append((lease, cohort["compatibility_key"]))
        self.release_latencies_ms.append((time.perf_counter() - started) * 1000)
        cohort["members"].remove(request_id)
        size = cohort["member_sizes"].pop(request_id)
        if request_id not in cohort["included_members"]:
            self.external_bytes[cohort_id] -= size
        if not cohort["members"]:
            self.pool.terminate(cohort["handle"])
            del self.cohorts[cohort_id]
            del self.external_bytes[cohort_id]
            self._log(cohort_id, "last_member_leave", started, request_id=request_id)
            return
        master_left = request_id == cohort["master_id"]
        if auto:
            self._request_rebuild(cohort_id, "master_leave" if master_left else "member_leave")
        self._log(cohort_id, "master_leave" if master_left else "member_leave",
                  started, request_id=request_id)

    def split(self, source_id: str, target_id: str, moving: set[str]) -> None:
        started = time.perf_counter()
        if not moving or target_id in self.cohorts:
            raise ValueError("split requires a nonempty target and a new target cohort")
        for request_id in sorted(moving):
            self.leave(source_id, request_id, auto=False)
            self.join(target_id, request_id, auto=False)
        self._request_rebuild(source_id, "split")
        self._request_rebuild(target_id, "split")
        self._log(target_id, "split", started, source_id=source_id, members=sorted(moving))

    def inject_switch_failure(self, cohort_id: str) -> bool:
        return self._rebuild(cohort_id, "injected_failure", fail_after_create=True)

    def recover(self, cohort_id: str) -> bool:
        return self._rebuild(cohort_id, "failure_recovery")

    def advance(self, duration_s: float) -> None:
        if duration_s < 0:
            raise ValueError("duration must be non-negative")
        started = time.perf_counter()
        self.resident_bytes_s += self._total_bytes() * duration_s
        self.logical_time += duration_s
        self.periodic_elapsed += duration_s
        while self.arm == "S1_periodic" and self.periodic_elapsed >= self.config.period_s:
            self.periodic_elapsed -= self.config.period_s
            for cohort_id in sorted(list(self.cohorts)):
                self._rebuild(cohort_id, "periodic_rebuild")
        self._log("", "advance", started, duration_s=duration_s)

    def audit(self) -> dict:
        dangling = 0
        overwritten = 0
        cross_tenant = 0
        for (cohort_id, request_id), lease in self.leases.items():
            try:
                value = self.pool.read(lease)
            except RuntimeError:
                dangling += 1
                continue
            if value != self.snapshots[(lease.state_handle, lease.state_version)]:
                overwritten += 1
            if value["compatibility_key"] != self.cohorts[cohort_id]["compatibility_key"]:
                cross_tenant += 1
        for lease, compatibility_key in self.released_leases:
            try:
                self.pool.read(lease)
                dangling += 1
            except RuntimeError:
                pass
        return {
            "dangling_references": dangling,
            "active_basis_inplace_overwrites": overwritten,
            "cross_tenant_pointers": cross_tenant,
            "pending_switches": sum(c["pending_version"] is not None for c in self.cohorts.values()),
            "stale_master_log_events": sum(e["stale_master"] for e in self.events),
        }

    def summary(self) -> dict:
        return {
            "arm": self.arm, "config": asdict(self.config),
            "workload": "synthetic_control_plane_not_GPU_serving",
            "resident_bytes_s": self.resident_bytes_s,
            "resident_gib_s": self.resident_bytes_s / 2**30,
            "version_creations": self.version_creations,
            "switch_completions": self.switch_completions,
            "switch_failures": self.switch_failures,
            "recoveries": self.recoveries,
            "planner_skips": self.planner_skips,
            "double_version_peak_bytes": self.double_version_peak_bytes,
            "release_latency_ms_mean": (sum(self.release_latencies_ms) / len(self.release_latencies_ms)
                                         if self.release_latencies_ms else 0.0),
            "release_latency_ms_max": max(self.release_latencies_ms, default=0.0),
            "event_log_wall_ms_sum": sum(e["wall_time_ms"] for e in self.events),
            "final_pool_stats": self.pool.stats(),
            "audit": self.audit(),
        }


def run_standard_lifecycle(arm: str, config: LifecycleConfig | None = None) -> LifecycleExperiment:
    exp = LifecycleExperiment(arm, config)
    exp.join("cohort_a", "r1")
    exp.advance(1.0)
    for request_id in ("r2", "r3", "r4"):
        exp.join("cohort_a", request_id)
    exp.advance(2.0)
    exp.leave("cohort_a", "r3")
    exp.advance(1.0)
    for request_id in ("r5", "r6"):
        exp.join("cohort_a", request_id)
    exp.advance(1.0)
    exp.leave("cohort_a", "r1")
    exp.advance(1.0)
    exp.split("cohort_a", "cohort_b", {"r4", "r5"})
    exp.advance(1.0)
    if arm in ("S2_vdc", "S3_vdc_planner"):
        exp.inject_switch_failure("cohort_a")
        exp.advance(0.1)
        exp.recover("cohort_a")
    for cohort_id in sorted(list(exp.cohorts)):
        for request_id in sorted(list(exp.cohorts[cohort_id]["members"])):
            exp.leave(cohort_id, request_id)
    exp.advance(1.0)
    return exp

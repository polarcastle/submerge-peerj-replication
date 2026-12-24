import pytest

from submerge.serving.lifecycle import ARMS, LifecycleExperiment, run_standard_lifecycle


def test_all_arms_meet_final_correctness_gate_and_record_arm_behavior():
    for arm in ARMS:
        exp = run_standard_lifecycle(arm)
        summary = exp.summary()
        audit = summary["audit"]
        assert audit["dangling_references"] == 0, arm
        assert audit["active_basis_inplace_overwrites"] == 0, arm
        assert audit["cross_tenant_pointers"] == 0, arm
        assert audit["pending_switches"] == 0, arm
        assert summary["final_pool_stats"] == {"versions": 0, "handles": 0, "bytes": 0, "references": 0}
        if arm == "S0_static":
            assert summary["version_creations"] == 0
            assert summary["double_version_peak_bytes"] == 0
            assert audit["stale_master_log_events"] > 0
        if arm == "S1_periodic":
            assert summary["version_creations"] >= 2
        if arm in ("S2_vdc", "S3_vdc_planner"):
            assert summary["switch_failures"] == 1
            assert summary["recoveries"] == 1
            assert audit["stale_master_log_events"] == 0


def test_master_leave_and_draining_failure_preserve_version_correctness():
    exp = LifecycleExperiment("S2_vdc")
    exp.join("c", "a")
    exp.join("c", "b")
    old_version = exp.cohorts["c"]["current_version"]
    exp.leave("c", "a")
    assert exp.cohorts["c"]["master_id"] == "b"
    assert exp.cohorts["c"]["current_version"] > old_version
    assert exp.audit()["stale_master_log_events"] == 0
    assert not exp.inject_switch_failure("c")
    assert exp.cohorts["c"]["pending_version"] is not None
    assert exp.pool.stats("c_state")["versions"] == 2
    assert exp.audit()["pending_switches"] == 1
    assert exp.recover("c")
    assert exp.cohorts["c"]["pending_version"] is None
    assert exp.audit()["pending_switches"] == 0
    assert exp.audit()["dangling_references"] == 0
    exp.leave("c", "b")
    assert exp.pool.stats()["versions"] == 0


def test_last_exit_allows_same_cohort_id_to_register_again():
    exp = LifecycleExperiment("S0_static")
    exp.join("c", "a")
    exp.leave("c", "a")
    exp.join("c", "b")
    assert exp.cohorts["c"]["current_version"] == 1
    assert exp.pool.stats("c_state")["versions"] == 1
    exp.leave("c", "b")
    assert exp.pool.stats()["versions"] == 0


def test_cross_tenant_join_is_rejected_without_mutating_cohort():
    exp = LifecycleExperiment("S2_vdc")
    exp.join("c", "a", compatibility_key="tenant_a/default")
    with pytest.raises(PermissionError):
        exp.join("c", "b", compatibility_key="tenant_b/default")
    assert exp.cohorts["c"]["members"] == {"a"}
    assert exp.pool.stats("c_state")["references"] == 1
    exp.leave("c", "a")


def test_planner_reduces_rebuilds_without_losing_correctness():
    vdc = run_standard_lifecycle("S2_vdc")
    planner = run_standard_lifecycle("S3_vdc_planner")
    assert planner.version_creations < vdc.version_creations
    assert planner.planner_skips > 0
    assert planner.resident_bytes_s <= vdc.resident_bytes_s
    assert planner.audit()["dangling_references"] == 0
    assert planner.audit()["active_basis_inplace_overwrites"] == 0

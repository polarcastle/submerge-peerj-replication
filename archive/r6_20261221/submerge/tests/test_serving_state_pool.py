import pytest

from submerge.serving.state_pool import StateLease, StatePool


def test_pin_read_release_is_idempotent_and_isolated():
    pool = StatePool()
    ref = pool.register("domain", {"kv": [1]}, 100)
    lease = pool.acquire("request", ref.state_handle, 1, "domain")
    assert pool.acquire("request", ref.state_handle, 1, "domain") == lease
    assert pool.refcount(ref.state_handle, 1) == 1
    assert pool.read(lease) == {"kv": [1]}
    with pytest.raises(PermissionError):
        pool.acquire("other", ref.state_handle, 1, "other_domain")
    assert pool.release(lease)
    assert not pool.release(lease)
    with pytest.raises(RuntimeError):
        pool.read(lease)


def test_version_switch_pins_old_state_and_drains_without_inplace_overwrite():
    pool = StatePool()
    ref = pool.register("domain", "v1", 100)
    old_lease = pool.acquire("old_request", ref.state_handle, 1, "domain")
    version = pool.create_version(ref.state_handle, "v2", 80)
    assert version == 2
    assert pool.read(old_lease) == "v1"
    with pytest.raises(RuntimeError):
        pool.acquire("new_request", ref.state_handle, 1, "domain")
    new_lease = pool.acquire("new_request", ref.state_handle, 2, "domain")
    assert pool.read(new_lease) == "v2"
    assert pool.stats() == {"versions": 2, "handles": 1, "bytes": 180, "references": 2}
    pool.release(old_lease)
    assert pool.stats()["versions"] == 1
    pool.release(new_lease)
    assert pool.terminate(ref.state_handle, 2)
    assert pool.stats()["versions"] == 0


def test_draining_state_cannot_acquire_and_active_termination_is_rejected():
    pool = StatePool()
    ref = pool.register("domain", "value", 1)
    lease = pool.acquire("request", ref.state_handle)
    pool.drain(ref.state_handle)
    with pytest.raises(RuntimeError):
        pool.acquire("another", ref.state_handle)
    with pytest.raises(RuntimeError):
        pool.terminate(ref.state_handle)
    pool.release(lease)
    assert pool.stats()["versions"] == 0
    assert not pool.release(StateLease("request", ref.state_handle, 1))


def test_latest_draining_release_clears_version_index_and_allows_reregister():
    pool = StatePool()
    ref = pool.register("domain", "v1", 100)
    lease = pool.acquire("request", ref.state_handle)
    pool.drain(ref.state_handle)
    pool.release(lease)
    assert pool.stats()["versions"] == 0
    replacement = pool.register("domain", "v2", 80, state_handle=ref.state_handle)
    assert replacement.state_version == 1
    assert pool.is_usable(ref.state_handle, 1, "domain")

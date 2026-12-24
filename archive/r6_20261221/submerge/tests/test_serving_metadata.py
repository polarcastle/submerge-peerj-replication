from dataclasses import replace

import pytest

from submerge.serving.metadata import MetadataConflict, MetadataStore
from submerge.serving.schema import CacheEntry, CacheEntryState, Cohort


def test_sqlite_crud_optimistic_concurrency_and_tombstones(tmp_path):
    path = tmp_path / "metadata.db"
    store = MetadataStore(path)
    entry = CacheEntry("r0", "domain", "h", 1, expires_at=100.0)
    store.insert_entry(entry)
    assert store.get_entry("r0") == entry

    updated = store.update_entry(replace(entry, refcount=2), expected_generation=1)
    assert updated.generation == 2
    with pytest.raises(MetadataConflict):
        store.update_entry(replace(entry, refcount=3), expected_generation=1)
    assert store.get_entry("r0").refcount == 2

    cohort = Cohort("c0", "domain", "r0", layer_masks={"3": [True, False]})
    saved = store.put_cohort(cohort)
    assert saved.generation == 1
    assert store.get_cohort("c0").layer_masks == {"3": [True, False]}
    assert store.put_cohort(saved).generation == 2

    deleted = store.delete_entry("r0")
    assert deleted.entry_id == "r0"
    assert store.get_entry("r0") is None
    assert store.tombstone_generation("r0") == 3
    store.close()

    reopened = MetadataStore(path)
    assert reopened.tombstone_generation("r0") == 3
    assert reopened.get_cohort("c0").generation == 2
    reopened.close()


def test_expiration_and_stale_state_reconciliation():
    store = MetadataStore()
    store.insert_entry(CacheEntry("a", "d", "ha", 1, expires_at=10.0))
    store.insert_entry(CacheEntry("b", "d", "hb", 2, expires_at=100.0))
    expired = store.expire_due(now=20.0)
    assert [x.entry_id for x in expired] == ["a"]
    assert store.get_entry("a").state == CacheEntryState.DRAINING
    assert store.get_entry("b").state == CacheEntryState.ACTIVE
    assert [x.entry_id for x in store.stale_entries({("hb", 2)})] == ["a"]
    store.close()

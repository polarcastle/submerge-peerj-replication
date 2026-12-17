import pytest

from scripts.rev7_sync_notes import _merge_text


def test_notes_merge_preserves_independent_append_only_sections():
    local = "header\n\n## 1. first\nold\n\n## 3. third\nlocal\n"
    remote = "header\n\n## 1. first\nold\n\n## 2. second\nremote\n"
    merged = _merge_text(local, remote)
    assert merged.index("## 1.") < merged.index("## 2.") < merged.index("## 3.")
    assert "local" in merged and "remote" in merged


def test_notes_merge_rejects_conflicting_sections():
    with pytest.raises(ValueError, match="conflicting NOTES.md sections"):
            _merge_text("header\n\n## 1. first\nlocal\n", "header\n\n## 1. first\nremote\n")


def test_notes_merge_allows_distinct_titles_with_same_number():
    local = "header\n\n## 6. validation\nold\n\n## 6. pause\nrecord\n"
    merged = _merge_text(local, local)
    assert "validation" in merged and "pause" in merged

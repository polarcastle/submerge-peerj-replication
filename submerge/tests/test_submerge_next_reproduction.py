from pathlib import Path

from reproduce_submerge_next_result import verify_next_evidence


def test_final_submerge_next_evidence_recomputes_and_preserves_negative_quality():
    root = Path(__file__).resolve().parents[2] / "evidence" / "submerge_next"
    result = verify_next_evidence(root)
    assert result["status"] == "submerge_next_reproduction_pass"
    assert result["payload_bytes"]["aligned_allocated"] == 114622084
    assert not result["native_quality_pass"]

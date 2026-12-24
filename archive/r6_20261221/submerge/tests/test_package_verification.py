import hashlib

import pytest

from verify_package import _manifest_entries, verify


def test_manifest_parser_and_curated_verifier_report_mismatches(tmp_path):
    payload = tmp_path / "record.json"
    payload.write_text('{"value": 1}\n')
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    (tmp_path / "manifest.sha256").write_text(f"{digest}  record.json\n")
    assert _manifest_entries(tmp_path / "manifest.sha256") == [(digest, "record.json")]
    result = verify(tmp_path)
    assert result["status"] == "curated_package_verification_fail"
    assert next(row for row in result["checks"] if row["name"] == "manifest_sha256")["status"] == "PASS"
    payload.write_text('{"value": 2}\n')
    result = verify(tmp_path)
    assert next(row for row in result["checks"] if row["name"] == "manifest_sha256")["status"] == "FAIL"
    (tmp_path / "manifest.sha256").write_text("not-a-manifest\n")
    with pytest.raises(ValueError, match="invalid manifest row"):
        _manifest_entries(tmp_path / "manifest.sha256")

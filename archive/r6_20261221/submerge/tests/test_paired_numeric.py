import pytest

from submerge.analysis.paired_numeric import paired_numeric_bootstrap, paired_records


def _rows():
    return [
        {"pair_id": "p0", "source_group_ids": ["g0"], "a": 100, "b": 90},
        {"pair_id": "p1", "source_group_ids": ["g0"], "a": 200, "b": 180},
        {"pair_id": "p2", "source_group_ids": ["g1"], "a": 50, "b": 40},
        {"pair_id": "p3", "source_group_ids": ["g2"], "a": 100, "b": 90},
    ]


def test_numeric_bootstrap_difference_and_ratio_use_paired_clusters():
    rows = _rows()
    difference = paired_numeric_bootstrap(rows, "a", "b", n_boot=100, seed=1)
    assert difference["observed"] == pytest.approx(-12.5)
    assert difference["n_clusters"] == 3
    assert difference["ci95"][0] <= difference["observed"] <= difference["ci95"][1]
    ratio = paired_numeric_bootstrap(rows, "a", "b", statistic="ratio", n_boot=100, seed=1)
    assert ratio["observed"] == pytest.approx(400 / 450)
    assert ratio["convention"] == "b_over_a"
    assert ratio["ci95"][0] <= ratio["observed"] <= ratio["ci95"][1]


def test_paired_records_preserves_source_groups_and_rejects_duplicates():
    pairs = paired_records(_rows(), _rows())
    assert len(pairs) == 4 and pairs[0]["source_group_ids"] == ["g0"]
    with pytest.raises(ValueError, match="duplicate"):
        paired_records([_rows()[0], _rows()[0]], _rows())


def test_numeric_bootstrap_rejects_zero_ratio_and_unknown_statistic():
    rows = _rows()
    rows[0]["a"] = 0
    with pytest.raises(ValueError, match="non-zero"):
        paired_numeric_bootstrap(rows, "a", "b", statistic="ratio")
    with pytest.raises(ValueError, match="statistic"):
        paired_numeric_bootstrap(rows, "a", "b", statistic="median")

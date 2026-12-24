from pathlib import Path

from scripts import rev7_e22_figure as module


def test_e22_figure_preserves_measurements_and_separates_legend(tmp_path):
    inputs = [
        Path(__file__).resolve().parents[2] / "evidence/e22" / name
        for name in ("compare_original.json", "compare_pair1.json", "compare_pair2.json")
    ]
    result = module.render_e22(inputs, tmp_path / "fig2.png")
    assert result["data"]["n_cases"] == 36
    assert result["data"]["project_better_cases"] == 36
    assert abs(result["data"]["reuse_overall"] - 2.0973762489027448) < 1e-12
    assert abs(result["data"]["project_overall"] - 0.24803204906897414) < 1e-12
    assert result["layout"]["layout_pass"] is True
    assert result["layout"]["left_legend_bar_max_intersection_px2"] == 0.0
    assert result["layout"]["left_title_bar_max_intersection_px2"] == 0.0

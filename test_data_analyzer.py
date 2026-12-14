#!/usr/bin/env python3
"""
Tests for data_analyzer.py - runnable with pytest or directly.
created by sandesh's agent

    python test_data_analyzer.py     # plain runner, no pytest needed
    pytest -q                        # if pytest is installed
"""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from data_analyzer import (
    DataAnalyzer,
    analyze_correlations,
    create_sample_data,
    detect_outliers_iqr,
    load_data,
)


def _analyzer(tmp: Path) -> DataAnalyzer:
    df = create_sample_data(str(tmp / "sample.csv"), n=100, seed=42)
    a = DataAnalyzer(df=df)
    return a


def test_create_and_load():
    with tempfile.TemporaryDirectory() as d:
        df = create_sample_data(str(Path(d) / "s.csv"))
        assert df.shape == (100, 5)
        loaded = load_data(str(Path(d) / "s.csv"))
        assert loaded.shape == (100, 5)


def test_load_missing_file():
    with pytest.raises(FileNotFoundError):
        load_data("/nonexistent/nope.csv")


def test_summary_and_info():
    with tempfile.TemporaryDirectory() as d:
        a = _analyzer(Path(d))
        assert a.get_info()["shape"] == (100, 5)
        summary = a.get_summary()
        assert "salary" in summary.columns and "mean" in summary.index


def test_correlation_diagonal_is_one():
    with tempfile.TemporaryDirectory() as d:
        corr = _analyzer(Path(d)).get_correlation_matrix()
        for col in corr.columns:
            assert abs(corr.loc[col, col] - 1.0) < 1e-9


def test_outliers_iqr_and_zscore():
    with tempfile.TemporaryDirectory() as d:
        a = _analyzer(Path(d))
        assert isinstance(a.detect_outliers("salary", method="iqr"), list)
        assert isinstance(a.detect_outliers("salary", method="zscore"), list)
        with pytest.raises(ValueError):
            a.detect_outliers("salary", method="bogus")
        with pytest.raises(ValueError):
            a.detect_outliers("no_such_col")


def test_detect_outliers_iqr_bounds():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 100]})
    lower, upper, idx = detect_outliers_iqr(df, "x")
    assert lower < upper and 5 in idx  # the row with value 100


def test_plots_save_files():
    """Regression test for the line-169 SyntaxError in the heatmap call."""
    with tempfile.TemporaryDirectory() as d:
        a = _analyzer(Path(d))
        heat = Path(d) / "heat.png"
        a.plot_correlation_heatmap(save_path=str(heat))  # fmt='.2f' path
        assert heat.exists() and heat.stat().st_size > 0
        hist = Path(d) / "hist.png"
        a.plot_histograms(save_path=str(hist))
        assert hist.exists() and hist.stat().st_size > 0


def test_export_report_and_module_correlation():
    with tempfile.TemporaryDirectory() as d:
        a = _analyzer(Path(d))
        out = a.export_report(str(Path(d) / "report.txt"))
        assert Path(out).exists()
        assert "Data Analysis Report" in Path(out).read_text()
        assert analyze_correlations(a.df) is not None


if __name__ == "__main__":
    tests = [
        v for k, v in sorted(globals().items()) if k.startswith("test_")
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(tests)} tests passed.")

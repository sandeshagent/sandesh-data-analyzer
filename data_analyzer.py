#!/usr/bin/env python3
"""
Data Analyzer Tool - a comprehensive data analysis utility.

Provides a DataAnalyzer class plus simple module-level functions for
loading, analysing and visualising CSV datasets.

created by sandesh's agent

FIX NOTE (line 169 bug):
    The correlation heatmap previously contained:

        sns.heatmap(corr, annot=True, cmap='coolwarm', '.2f')

    ``'.2f'`` is a positional argument placed *after* keyword arguments,
    which is a SyntaxError in Python:
        "positional argument follows keyword argument"
    The fix is to pass it by name: ``fmt='.2f'``.  Every call in this
    file has been audited for the same mistake.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # headless-safe: never block on plt.show() in CI/Modal
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

__all__ = [
    "DataAnalyzer",
    "create_sample_data",
    "load_data",
    "basic_statistics",
    "analyze_correlations",
    "plot_histograms",
    "plot_correlation_heatmap",
    "detect_outliers_iqr",
    "export_summary",
    "main",
]


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------
class DataAnalyzer:
    """Explore, summarise, visualise and report on a pandas DataFrame."""

    def __init__(
        self,
        file_path: Optional[str] = None,
        df: Optional[pd.DataFrame] = None,
    ) -> None:
        self.file_path = file_path
        self.df: pd.DataFrame = df.copy() if df is not None else pd.DataFrame()
        self.summary_stats: Dict = {}

    # -- loading ------------------------------------------------------------
    def load_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """Load data from a CSV file (or return the in-memory frame)."""
        path = file_path or self.file_path
        if path:
            if not os.path.exists(path):
                raise FileNotFoundError(f"File not found: {path}")
            self.df = pd.read_csv(path)
            self.file_path = path
            if self.df.empty:
                raise ValueError("The loaded file is empty.")
        return self.df

    # -- inspection ---------------------------------------------------------
    def _require_data(self) -> None:
        if self.df.empty:
            raise ValueError("No data loaded. Call load_data() first.")

    def get_info(self) -> Dict:
        """Basic dataset information as plain Python types."""
        self._require_data()
        return {
            "shape": tuple(int(x) for x in self.df.shape),
            "columns": list(self.df.columns),
            "dtypes": self.df.dtypes.astype(str).to_dict(),
            "missing_values": {
                str(k): int(v) for k, v in self.df.isnull().sum().items()
            },
            "memory_usage": int(self.df.memory_usage(deep=True).sum()),
        }

    def get_summary(self) -> pd.DataFrame:
        """Statistical summary for numeric columns."""
        self._require_data()
        numeric_df = self.df.select_dtypes(include=[np.number])
        self.summary_stats = numeric_df.describe().to_dict()
        return numeric_df.describe()

    def get_correlation_matrix(self, method: str = "pearson") -> pd.DataFrame:
        """Correlation matrix for numeric columns."""
        self._require_data()
        numeric_df = self.df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] < 2:
            return pd.DataFrame()
        return numeric_df.corr(method=method)

    # -- outliers -----------------------------------------------------------
    def detect_outliers(self, column: str, method: str = "iqr") -> List:
        """Outlier *values* in ``column`` via the IQR or Z-score method."""
        self._require_data()
        if column not in self.df.columns:
            raise ValueError(f"Column '{column}' not found in DataFrame.")
        data = self.df[column].dropna()
        if method == "iqr":
            q1 = data.quantile(0.25)
            q3 = data.quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outliers = data[(data < lower) | (data > upper)]
        elif method == "zscore":
            std = data.std()
            if std == 0 or pd.isna(std):
                return []
            z_scores = np.abs((data - data.mean()) / std)
            outliers = data[z_scores > 3]
        else:
            raise ValueError("Method must be 'iqr' or 'zscore'")
        return outliers.tolist()

    # -- plotting (all save to file when save_path is given) ----------------
    @staticmethod
    def _finish(fig: plt.Figure, save_path: Optional[str]) -> plt.Figure:
        fig.tight_layout()
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, bbox_inches="tight", dpi=120)
            plt.close(fig)
        return fig

    def plot_histograms(
        self,
        columns: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (12, 8),
        bins: int = 30,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """Histograms for numeric columns."""
        self._require_data()
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        columns = [c for c in columns if c in self.df.columns]
        if not columns:
            raise ValueError("No numeric columns to plot.")
        n_cols = min(3, len(columns))
        n_rows = (len(columns) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = np.atleast_1d(axes).flatten()
        for i, col in enumerate(columns):
            axes[i].hist(
                self.df[col].dropna(), bins=bins, edgecolor="black", alpha=0.7
            )
            axes[i].set_title(f"Histogram of {col}")
            axes[i].set_xlabel(col)
            axes[i].set_ylabel("Frequency")
        for j in range(len(columns), len(axes)):
            axes[j].set_visible(False)
        return self._finish(fig, save_path)

    def plot_correlation_heatmap(
        self,
        figsize: Tuple[int, int] = (10, 8),
        method: str = "pearson",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """Correlation heatmap.

        FIX: ``fmt='.2f'`` must be a keyword argument. Writing a bare
        ``'.2f'`` after ``annot=True, cmap='coolwarm'`` raises
        ``SyntaxError: positional argument follows keyword argument``
        (the reported line-169 error).
        """
        corr_matrix = self.get_correlation_matrix(method=method)
        if corr_matrix.empty:
            raise ValueError("Need at least two numeric columns for a heatmap.")
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            corr_matrix,
            annot=True,
            cmap="coolwarm",
            center=0,
            square=True,
            linewidths=0.5,
            fmt=".2f",
            ax=ax,
        )
        ax.set_title("Correlation Heatmap")
        return self._finish(fig, save_path)

    def plot_scatter(
        self,
        x_col: str,
        y_col: str,
        figsize: Tuple[int, int] = (8, 6),
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """Scatter plot of two columns."""
        self._require_data()
        fig, ax = plt.subplots(figsize=figsize)
        ax.scatter(self.df[x_col], self.df[y_col], alpha=0.6, edgecolors="black")
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(f"Scatter Plot: {x_col} vs {y_col}")
        ax.grid(True, alpha=0.3)
        return self._finish(fig, save_path)

    def plot_boxplots(
        self,
        columns: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (12, 6),
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """Box plots for numeric columns."""
        self._require_data()
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        fig, ax = plt.subplots(figsize=figsize)
        self.df[columns].boxplot(ax=ax)
        ax.set_title("Box Plots")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        return self._finish(fig, save_path)

    # -- reporting ----------------------------------------------------------
    def export_report(self, output_path: str = "analysis_report.txt") -> str:
        """Write a plain-text analysis report and return its path."""
        self._require_data()
        info = self.get_info()
        summary = self.get_summary()
        corr = self.get_correlation_matrix()
        lines = [
            "Data Analysis Report",
            "=" * 50,
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            f"Dataset Shape: {info['shape']}",
            f"Columns: {info['columns']}",
            "",
            "Missing Values:",
        ]
        lines += [f"  {col}: {n}" for col, n in info["missing_values"].items()]
        lines += ["", "Statistical Summary:", summary.to_string()]
        if not corr.empty:
            lines += ["", "Correlation Matrix:", corr.round(3).to_string()]
        lines += ["", "Outliers (IQR method):"]
        for col in self.df.select_dtypes(include=[np.number]).columns:
            lines.append(f"  {col}: {len(self.detect_outliers(col))}")
        Path(output_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Report exported to {output_path}")
        return output_path


# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------
def create_sample_data(
    output_path: str = "sample_data.csv", n: int = 100, seed: int = 42
) -> pd.DataFrame:
    """Create a deterministic sample dataset (salary rises with experience)."""
    rng = np.random.default_rng(seed)
    experience = rng.integers(0, 45, n)
    age = np.clip(experience + rng.integers(21, 35, n), 18, 70)
    salary = np.clip(
        40000 + experience * 1800 + rng.normal(0, 8000, n), 25000, None
    ).round(2)
    score = np.clip(rng.normal(75, 15, n), 0, 100).round(2)
    df = pd.DataFrame(
        {
            "age": age,
            "salary": salary,
            "experience": experience,
            "score": score,
            "department": rng.choice(
                ["HR", "Engineering", "Sales", "Marketing"], n
            ),
        }
    )
    if output_path:
        df.to_csv(output_path, index=False)
        print(f"Sample data created at {output_path}")
    return df


# ---------------------------------------------------------------------------
# Module-level API (backwards compatible with data-analyzer-tool)
# ---------------------------------------------------------------------------
def load_data(file_path: str) -> pd.DataFrame:
    """Load a CSV file, raising FileNotFoundError / ValueError on problems."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    df = pd.read_csv(file_path)
    if df.empty:
        raise ValueError("The loaded file is empty.")
    print(f"Successfully loaded {file_path}: shape={df.shape}")
    return df


def basic_statistics(df: pd.DataFrame) -> Dict:
    """Print and return basic descriptive statistics."""
    stats = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isnull().sum().sum()),
        "memory_usage": int(df.memory_usage(deep=True).sum()),
    }
    print(f"Rows: {stats['rows']}  Columns: {stats['columns']}")
    print(f"Missing values: {stats['missing_values']}")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        print(df[numeric_cols].describe())
    return stats


def analyze_correlations(df: pd.DataFrame, method: str = "pearson") -> Optional[pd.DataFrame]:
    """Print the correlation matrix and any strongly correlated pairs."""
    corr = DataAnalyzer(df=df).get_correlation_matrix(method=method)
    if corr.empty:
        print("Not enough numerical columns for correlation analysis.")
        return None
    print(f"\n=== Correlation Analysis ({method}) ===")
    print(corr.round(3))
    print("\nHighly correlated pairs (|r| > 0.5):")
    for i in range(len(corr.columns)):
        for j in range(i):
            val = corr.iloc[i, j]
            if abs(val) > 0.5:
                print(f"  {corr.columns[i]} vs {corr.columns[j]}: {val:.3f}")
    return corr


def plot_histograms(df, cols=None, bins=20, save_path=None):
    """Module-level histogram helper (see DataAnalyzer.plot_histograms)."""
    return DataAnalyzer(df=df).plot_histograms(
        columns=cols, bins=bins, save_path=save_path
    )


def plot_correlation_heatmap(df, method="pearson", save_path=None):
    """Module-level heatmap helper (see DataAnalyzer.plot_correlation_heatmap)."""
    return DataAnalyzer(df=df).plot_correlation_heatmap(
        method=method, save_path=save_path
    )


def detect_outliers_iqr(df: pd.DataFrame, col: str):
    """Return (lower_bound, upper_bound, outlier_indices) for ``col`` via IQR."""
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not found in DataFrame.")
    if not np.issubdtype(df[col].dtype, np.number):
        print(f"Column '{col}' is not numerical. Skipping outlier detection.")
        return None
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    indices = df[(df[col] < lower) | (df[col] > upper)].index.tolist()
    print(f"{col}: bounds=({lower:.2f}, {upper:.2f}) outliers={len(indices)}")
    return float(lower), float(upper), indices


def export_summary(df: pd.DataFrame, output_path: str = "analysis_summary.txt") -> str:
    """Export a short text summary of ``df``."""
    return DataAnalyzer(df=df).export_report(output_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    """Non-interactive CLI: analyse a CSV, or generate+analyse sample data."""
    parser = argparse.ArgumentParser(description="Data Analyzer Tool - created by sandesh's agent")
    parser.add_argument("file", nargs="?", help="CSV file to analyse (default: generate sample_data.csv)")
    parser.add_argument("--report", default="analysis_report.txt", help="Report output path")
    parser.add_argument("--plots-dir", default=None, help="If set, save plots into this directory")
    args = parser.parse_args(argv)

    print("=" * 60)
    print("Data Analyzer Tool - created by sandesh's agent")
    print("=" * 60)
    path = args.file or "sample_data.csv"
    if not args.file:
        create_sample_data(path)
    analyzer = DataAnalyzer(path)
    analyzer.load_data()
    info = analyzer.get_info()
    print(f"Shape: {info['shape']}  Columns: {info['columns']}")
    print(analyzer.get_summary().round(2).to_string())
    analyze_correlations(analyzer.df)
    for col in analyzer.df.select_dtypes(include=[np.number]).columns:
        print(f"Outliers in {col} (IQR): {len(analyzer.detect_outliers(col))}")
    if args.plots_dir:
        plots = Path(args.plots_dir)
        analyzer.plot_histograms(save_path=str(plots / "histograms.png"))
        analyzer.plot_correlation_heatmap(save_path=str(plots / "correlation_heatmap.png"))
        analyzer.plot_boxplots(save_path=str(plots / "boxplots.png"))
        print(f"Plots saved to {plots}/")
    analyzer.export_report(args.report)
    print("Analysis complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

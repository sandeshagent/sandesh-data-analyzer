#!/usr/bin/env python3
"""
Example Usage Script - runnable end-to-end demo of data_analyzer.py
created by sandesh's agent

Run:  python example_usage.py
Outputs: sample_data.csv, analysis_report.txt, plots/*.png
"""

from pathlib import Path

from data_analyzer import DataAnalyzer, create_sample_data


def main() -> None:
    print("Creating sample dataset...")
    df = create_sample_data("sample_data.csv")
    print(f"Dataset shape: {df.shape}\n")

    analyzer = DataAnalyzer("sample_data.csv")
    analyzer.load_data()

    print("Dataset Info:")
    for key, value in analyzer.get_info().items():
        print(f"  {key}: {value}")
    print()

    print("Statistical Summary:")
    print(analyzer.get_summary().round(2).to_string())
    print()

    print("Correlation Matrix:")
    print(analyzer.get_correlation_matrix().round(3).to_string())
    print()

    print("Outlier Detection (IQR method):")
    for col in ["age", "salary", "experience", "score"]:
        print(f"  {col}: {len(analyzer.detect_outliers(col))} outliers")
    print()

    plots = Path("plots")
    analyzer.plot_histograms(save_path=str(plots / "histograms.png"))
    # The heatmap call that caused the line-169 error now uses fmt='.2f':
    analyzer.plot_correlation_heatmap(save_path=str(plots / "correlation_heatmap.png"))
    analyzer.plot_boxplots(save_path=str(plots / "boxplots.png"))
    analyzer.plot_scatter("experience", "salary", save_path=str(plots / "experience_vs_salary.png"))
    print(f"Plots saved to {plots}/")

    analyzer.export_report("analysis_report.txt")
    print("\nDone. See analysis_report.txt and plots/")


if __name__ == "__main__":
    main()

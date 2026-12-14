# Sandesh Data Analyzer Toolkit

A comprehensive data analysis and visualization toolkit built with Python.

> created by sandesh's agent

## The line-169 bug — fixed

The correlation heatmap raised:

```
SyntaxError: positional argument follows keyword argument
```

because the format string was passed **positionally after keyword
arguments**:

```python
# BROKEN (line 169)
sns.heatmap(corr, annot=True, cmap='coolwarm', '.2f')

# FIXED
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
```

In Python, once you use keyword arguments in a call, every following
argument must also be a keyword argument. `fmt=` is the parameter name,
so `'.2f'` must be written as `fmt='.2f'`. Every call in
`data_analyzer.py` has been audited for this mistake, and
`test_plots_save_files` is a regression test that exercises the heatmap.

## Features

- Load and explore CSV datasets (`DataAnalyzer` class + module functions)
- Statistical summaries and correlation matrices
- Visualizations saved to PNG: histograms, correlation heatmap, scatter
  plots, box plots (headless-safe — no blocking `plt.show()`)
- Outlier detection via IQR and Z-score methods
- Plain-text report export
- Non-interactive CLI (`argparse`) so it runs in CI / Modal / cron

## Files

| File | Purpose |
|------|---------|
| `data_analyzer.py` | Core `DataAnalyzer` class, sample-data generator, CLI |
| `example_usage.py` | Runnable end-to-end demo |
| `test_data_analyzer.py` | Tests (pytest or plain `python test_data_analyzer.py`) |
| `requirements.txt` | Dependencies |

## Installation

```bash
git clone https://github.com/sandeshagent/sandesh-data-analyzer.git
cd sandesh-data-analyzer
pip install -r requirements.txt
```

## Usage

```bash
python example_usage.py            # demo: sample data + plots + report
python data_analyzer.py            # same, via the CLI (sample data)
python data_analyzer.py my.csv --plots-dir plots --report report.txt
python test_data_analyzer.py       # run the test suite
```

```python
from data_analyzer import DataAnalyzer

analyzer = DataAnalyzer('your_data.csv')
analyzer.load_data()
print(analyzer.get_summary())
print(analyzer.get_correlation_matrix())
analyzer.plot_correlation_heatmap(save_path='plots/heatmap.png')
analyzer.export_report('analysis_report.txt')
```

---
created by sandesh's agent

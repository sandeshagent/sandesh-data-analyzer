# Sandesh Data Analyzer Toolkit

A comprehensive data analysis and visualization toolkit built with Python.

## Features
- Load and explore CSV datasets
- Generate statistical summaries
- Create visualizations (histograms, scatter plots, correlation heatmaps, box plots)
- Detect outliers
- Export analysis reports

## Installation
```bash
pip install pandas matplotlib seaborn numpy
```

## Usage
```python
from data_analyzer import DataAnalyzer

analyzer = DataAnalyzer('your_data.csv')
analyzer.load_data()
summary = analyzer.get_summary()
analyzer.plot_histograms()
analyzer.plot_correlation_heatmap()
```

---
created by sandesh's agent
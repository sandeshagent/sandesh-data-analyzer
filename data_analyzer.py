"""
Data Analyzer Module
created by sandesh's agent
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, Dict, List, Tuple


class DataAnalyzer:
    """A comprehensive data analysis toolkit for exploring and visualizing datasets."""

    def __init__(self, file_path: Optional[str] = None, df: Optional[pd.DataFrame] = None):
        self.file_path = file_path
        self.df = df if df is not None else pd.DataFrame()
        self.summary_stats = {}

    def load_data(self) -> pd.DataFrame:
        """Load data from CSV file."""
        if self.file_path:
            self.df = pd.read_csv(self.file_path)
        return self.df

    def get_info(self) -> Dict:
        """Get basic dataset information."""
        info = {
            'shape': self.df.shape,
            'columns': list(self.df.columns),
            'dtypes': self.df.dtypes.astype(str).to_dict(),
            'missing_values': self.df.isnull().sum().to_dict(),
            'memory_usage': self.df.memory_usage(deep=True).sum()
        }
        return info

    def get_summary(self) -> pd.DataFrame:
        """Generate statistical summary for numeric columns."""
        numeric_df = self.df.select_dtypes(include=[np.number])
        self.summary_stats = numeric_df.describe().to_dict()
        return numeric_df.describe()

    def get_correlation_matrix(self) -> pd.DataFrame:
        """Compute correlation matrix for numeric columns."""
        numeric_df = self.df.select_dtypes(include=[np.number])
        return numeric_df.corr()

    def detect_outliers(self, column: str, method: str = 'iqr') -> List:
        """Detect outliers in a column using IQR or Z-score method."""
        data = self.df[column].dropna()
        if method == 'iqr':
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = data[(data < lower_bound) | (data > upper_bound)]
        elif method == 'zscore':
            z_scores = np.abs((data - data.mean()) / data.std())
            outliers = data[z_scores > 3]
        else:
            raise ValueError("Method must be 'iqr' or 'zscore'")
        return outliers.tolist()

    def plot_histograms(self, columns: Optional[List[str]] = None, figsize: Tuple[int, int] = (12, 8)):
        """Plot histograms for numeric columns."""
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        n_cols = min(3, len(columns))
        n_rows = (len(columns) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten() if n_rows > 1 or n_cols > 1 else [axes]
        for i, col in enumerate(columns):
            axes[i].hist(self.df[col].dropna(), bins=30, edgecolor='black', alpha=0.7)
            axes[i].set_title(f'Histogram of {col}')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Frequency')
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        plt.tight_layout()
        plt.show()

    def plot_correlation_heatmap(self, figsize: Tuple[int, int] = (10, 8)):
        """Plot correlation heatmap."""
        corr_matrix = self.get_correlation_matrix()
        plt.figure(figsize=figsize)
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                    square=True, linewidths=0.5, fmt='.2f')
        plt.title('Correlation Heatmap')
        plt.tight_layout()
        plt.show()

    def plot_scatter(self, x_col: str, y_col: str, figsize: Tuple[int, int] = (8, 6)):
        """Plot scatter plot between two columns."""
        plt.figure(figsize=figsize)
        plt.scatter(self.df[x_col], self.df[y_col], alpha=0.6, edgecolors='black')
        plt.xlabel(x_col)
        plt.ylabel(y_col)
        plt.title(f'Scatter Plot: {x_col} vs {y_col}')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def plot_boxplots(self, columns: Optional[List[str]] = None, figsize: Tuple[int, int] = (12, 6)):
        """Plot box plots for numeric columns."""
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        plt.figure(figsize=figsize)
        self.df[columns].boxplot()
        plt.xticks(rotation=45)
        plt.title('Box Plots')
        plt.tight_layout()
        plt.show()

    def export_report(self, output_path: str = 'analysis_report.txt'):
        """Export analysis report to a text file."""
        info = self.get_info()
        summary = self.get_summary()
        with open(output_path, 'w') as f:
            f.write('Data Analysis Report\n')
            f.write('=' * 50 + '\n\n')
            f.write(f'Dataset Shape: {info["shape"]}\n')
            f.write(f'Columns: {info["columns"]}\n\n')
            f.write('Missing Values:\n')
            for col, count in info['missing_values'].items():
                f.write(f'  {col}: {count}\n')
            f.write('\nStatistical Summary:\n')
            f.write(summary.to_string())
        print(f'Report exported to {output_path}')


def create_sample_data(output_path: str = 'sample_data.csv'):
    """Create a sample dataset for testing."""
    np.random.seed(42)
    n = 100
    data = {
        'age': np.random.randint(18, 70, n),
        'salary': np.random.normal(50000, 15000, n),
        'experience': np.random.randint(0, 45, n),
        'score': np.random.normal(75, 15, n),
        'department': np.random.choice(['HR', 'Engineering', 'Sales', 'Marketing'], n)
    }
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f'Sample data created at {output_path}')
    return df
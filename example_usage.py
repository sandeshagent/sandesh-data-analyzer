"""
Example Usage Script
created by sandesh's agent
"""

from data_analyzer import DataAnalyzer, create_sample_data


def main():
    # Create sample data
    print('Creating sample dataset...')
    df = create_sample_data('sample_data.csv')
    print(f'Dataset shape: {df.shape}\n')

    # Initialize analyzer
    analyzer = DataAnalyzer('sample_data.csv')
    analyzer.load_data()

    # Get dataset info
    print('Dataset Info:')
    info = analyzer.get_info()
    for key, value in info.items():
        print(f'  {key}: {value}')
    print()

    # Get statistical summary
    print('Statistical Summary:')
    summary = analyzer.get_summary()
    print(summary)
    print()

    # Detect outliers
    print('Outlier Detection (IQR method):')
    for col in ['age', 'salary', 'experience', 'score']:
        outliers = analyzer.detect_outliers(col)
        print(f'  {col}: {len(outliers)} outliers')
    print()

    # Export report
    analyzer.export_report('analysis_report.txt')


if __name__ == '__main__':
    main()
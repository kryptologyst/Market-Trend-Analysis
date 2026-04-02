# Market Trend Analysis

A comprehensive Business Operations & Analytics project for market trend analysis, forecasting, and evaluation. This tool provides advanced time series analysis capabilities with a focus on market trend detection, forecasting, and business-relevant metrics.

## ⚠️ IMPORTANT DISCLAIMER

**This tool is for research and educational purposes only. It is NOT intended for automated decision-making without human review. All forecasts and analyses should be interpreted by qualified professionals and should not be used as the sole basis for business decisions.**

## Features

- **Synthetic Data Generation**: Generate realistic market trend datasets with various patterns
- **Advanced Forecasting**: Multiple forecasting methods including ARIMA and Exponential Smoothing
- **Trend Analysis**: Comprehensive trend detection and pattern analysis
- **Model Evaluation**: Extensive evaluation metrics and model comparison
- **Interactive Visualization**: Plotly-based interactive dashboards
- **Business Metrics**: Cost-sensitive evaluation and service level analysis
- **Streamlit Demo**: User-friendly web interface for exploration

## Project Structure

```
market-trend-analysis/
├── src/                          # Source code
│   ├── data/                     # Data handling
│   │   ├── __init__.py
│   │   └── trend_data.py
│   ├── forecasting/              # Forecasting models
│   │   ├── __init__.py
│   │   └── trend_forecaster.py
│   ├── viz/                      # Visualization
│   │   ├── __init__.py
│   │   └── trend_plots.py
│   ├── eval/                     # Evaluation
│   │   ├── __init__.py
│   │   └── trend_evaluator.py
│   └── utils/                    # Utilities
│       ├── __init__.py
│       └── config.py
├── configs/                      # Configuration files
│   └── config.yaml
├── scripts/                      # Scripts
│   └── run_analysis.py
├── tests/                        # Tests
│   └── test_market_trend_analysis.py
├── demo/                         # Demo applications
│   └── streamlit_app.py
├── data/                         # Data directories
│   ├── raw/
│   ├── processed/
│   └── external/
├── assets/                       # Output assets
│   ├── plots/
│   ├── models/
│   └── data/
├── pyproject.toml               # Project configuration
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## Installation

### Prerequisites

- Python 3.10 or higher
- pip or conda package manager

### Setup

1. **Clone or download the project**:
   ```bash
   cd market-trend-analysis
   ```

2. **Install dependencies**:
   ```bash
   pip install -e .
   ```

   Or for development with additional tools:
   ```bash
   pip install -e ".[dev]"
   ```

3. **Verify installation**:
   ```bash
   python -c "import src.data.trend_data; print('Installation successful')"
   ```

## Quick Start

### 1. Generate Sample Data

```python
from src.data.trend_data import MarketTrendDataGenerator

# Generate synthetic market trend data
generator = MarketTrendDataGenerator()
data = generator.generate_trend_data(
    periods=52,  # 1 year of weekly data
    trends=["AI Tools", "Remote Work", "Sustainability"]
)

print(data.head())
```

### 2. Analyze Trends

```python
from src.forecasting.trend_forecaster import MarketTrendForecaster
from src.viz.trend_plots import TrendVisualizer

# Create forecaster
forecaster = MarketTrendForecaster()

# Analyze AI Tools trend
ai_tools_data = data["AI Tools"]
results = forecaster.forecast_trend(ai_tools_data, steps=12)

print(f"Forecast method: {results['method']}")
print(f"Trend type: {results['trend_type']}")

# Create visualizations
visualizer = TrendVisualizer()
visualizer.plot_trends(data)
```

### 3. Run Interactive Demo

```bash
streamlit run demo/streamlit_app.py
```

### 4. Command Line Usage

```bash
# Generate synthetic data
python scripts/run_analysis.py --action generate_data --periods 52

# Analyze trends
python scripts/run_analysis.py --action analyze

# Perform forecasting
python scripts/run_analysis.py --action forecast --forecast-steps 12

# Evaluate models
python scripts/run_analysis.py --action evaluate

# Run demo
python scripts/run_analysis.py --action demo
```

## Configuration

The project uses YAML configuration files for easy customization. Key configuration areas:

- **Data**: Trends, synthetic data parameters, file paths
- **Model**: Forecasting methods, evaluation parameters
- **Visualization**: Plot styles, colors, output formats
- **Business**: Cost parameters, service level targets
- **Compliance**: Privacy settings, governance rules

Example configuration:
```yaml
data:
  seed: 42
  trends: ["AI Tools", "Remote Work", "Sustainability"]
  synthetic:
    periods: 52
    freq: "W"
    noise_level: 0.1

model:
  forecasting:
    methods: ["arima", "exponential_smoothing"]
  evaluation:
    test_size: 12
    metrics: ["mae", "rmse", "mape", "r2"]
```

## Data Schema

### Input Data Format

The tool expects time series data in the following format:

```csv
Date,AI Tools,Remote Work,Sustainability
2024-01-01,120,300,100
2024-01-08,135,280,105
...
```

- **Date**: Time index (datetime format)
- **Columns**: Market trend names (e.g., "AI Tools", "Remote Work")
- **Values**: Search/mention volumes or other trend indicators

### Synthetic Data Generation

The tool can generate realistic synthetic data with different patterns:

- **Growth**: Exponential growth with saturation
- **Decline**: Gradual decline patterns
- **Seasonal**: Seasonal patterns with growth
- **Cyclical**: Multiple cycle patterns
- **Random Walk**: Random walk with drift

## Forecasting Methods

### ARIMA (AutoRegressive Integrated Moving Average)
- Suitable for non-seasonal time series
- Automatic order selection
- Handles trend and autocorrelation

### Exponential Smoothing
- Suitable for seasonal time series
- Multiple trend and seasonal components
- Robust to outliers

### Automatic Method Selection
The system automatically selects the best method based on:
- Seasonality detection
- Trend characteristics
- Data length and quality

## Evaluation Metrics

### Forecast Accuracy
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Square Error
- **MAPE**: Mean Absolute Percentage Error
- **sMAPE**: Symmetric MAPE
- **MASE**: Mean Absolute Scaled Error
- **R²**: Coefficient of Determination

### Business Metrics
- **Service Level**: Percentage of forecasts meeting target accuracy
- **Cost Analysis**: Overstock and understock costs
- **Directional Accuracy**: Correct trend direction prediction

### Trend Analysis
- **Growth Rate**: Total and average growth
- **Volatility**: Price/volume volatility
- **Trend Strength**: Statistical significance of trend
- **Seasonality**: Seasonal pattern strength

## Model Comparison

The tool provides comprehensive model comparison:

1. **Leaderboard**: Ranked by primary metric (default: MAE)
2. **Cross-validation**: Time series cross-validation results
3. **Business Impact**: Cost and service level analysis
4. **Statistical Significance**: Confidence intervals and tests

## Visualization Features

### Static Plots (Matplotlib)
- Trend analysis plots
- Forecast visualizations with confidence intervals
- Growth rate analysis
- Correlation matrices
- Anomaly detection plots

### Interactive Plots (Plotly)
- Interactive trend exploration
- Zoomable forecast charts
- Comprehensive dashboards
- Exportable HTML reports

## Business Applications

### Market Research
- Track emerging trends and technologies
- Analyze competitor market presence
- Identify seasonal patterns and cycles

### Strategic Planning
- Forecast market demand
- Plan resource allocation
- Assess market opportunities

### Risk Management
- Detect market anomalies
- Monitor trend volatility
- Assess forecast uncertainty

## Compliance & Governance

### Data Privacy
- Synthetic data generation for testing
- Anonymization capabilities
- Configurable data retention policies

### Model Governance
- Human review requirements
- Audit trail maintenance
- Model versioning and documentation

### Ethical Considerations
- Bias detection and mitigation
- Fairness in model evaluation
- Transparent decision processes

## Testing

Run the test suite:

```bash
# Run all tests
python -m pytest tests/

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=html

# Run specific test
python -m pytest tests/test_market_trend_analysis.py::TestDataGeneration
```

## Development

### Code Quality
- Type hints throughout
- Comprehensive docstrings
- Black code formatting
- Ruff linting

### Pre-commit Hooks
```bash
pip install pre-commit
pre-commit install
```

### Adding New Features
1. Follow the existing module structure
2. Add comprehensive tests
3. Update documentation
4. Ensure type hints and docstrings

## Limitations

- **Data Quality**: Results depend on input data quality
- **Market Volatility**: Extreme market conditions may affect accuracy
- **External Factors**: Model doesn't account for external shocks
- **Human Judgment**: Requires human interpretation and validation

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For questions, issues, or contributions:
- Create an issue in the repository
- Follow the code of conduct
- Provide detailed information for bug reports

## Changelog

### Version 1.0.0
- Initial release
- Synthetic data generation
- ARIMA and Exponential Smoothing forecasting
- Comprehensive evaluation metrics
- Interactive Streamlit demo
- Business-relevant analysis tools

---

**Remember**: This tool is for research and educational purposes only. Always validate results with domain experts and never rely solely on automated forecasts for critical business decisions.
# Market-Trend-Analysis

#!/usr/bin/env python3
"""Main script for Market Trend Analysis."""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data.trend_data import MarketTrendDataGenerator, create_sample_dataset
from src.forecasting.trend_forecaster import MarketTrendForecaster
from src.viz.trend_plots import TrendVisualizer, InteractiveVisualizer
from src.eval.trend_evaluator import evaluate_trend_analysis_pipeline
from src.utils.config import ConfigManager, setup_logging


def main():
    """Main function for Market Trend Analysis."""
    parser = argparse.ArgumentParser(description="Market Trend Analysis Tool")
    
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--action",
        type=str,
        choices=["generate_data", "analyze", "forecast", "evaluate", "demo"],
        default="analyze",
        help="Action to perform"
    )
    
    parser.add_argument(
        "--data-path",
        type=str,
        help="Path to data file (for analyze/forecast actions)"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Output directory for results"
    )
    
    parser.add_argument(
        "--trends",
        nargs="+",
        help="List of trends to analyze"
    )
    
    parser.add_argument(
        "--periods",
        type=int,
        default=52,
        help="Number of periods for synthetic data generation"
    )
    
    parser.add_argument(
        "--forecast-steps",
        type=int,
        default=12,
        help="Number of steps to forecast"
    )
    
    parser.add_argument(
        "--method",
        type=str,
        choices=["auto", "arima", "exponential_smoothing"],
        default="auto",
        help="Forecasting method"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Setup configuration and logging
    config_manager = ConfigManager(args.config)
    
    log_level = "DEBUG" if args.verbose else "INFO"
    config_manager.set("logging.level", log_level)
    setup_logging(config_manager)
    
    logger = logging.getLogger(__name__)
    logger.info("Starting Market Trend Analysis")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        if args.action == "generate_data":
            generate_data_action(config_manager, args, output_dir)
        elif args.action == "analyze":
            analyze_action(config_manager, args, output_dir)
        elif args.action == "forecast":
            forecast_action(config_manager, args, output_dir)
        elif args.action == "evaluate":
            evaluate_action(config_manager, args, output_dir)
        elif args.action == "demo":
            demo_action(config_manager, args, output_dir)
        
        logger.info("Market Trend Analysis completed successfully")
        
    except Exception as e:
        logger.error(f"Error during analysis: {e}")
        sys.exit(1)


def generate_data_action(config_manager, args, output_dir):
    """Generate synthetic data."""
    logger = logging.getLogger(__name__)
    logger.info("Generating synthetic data")
    
    # Get configuration
    data_config = config_manager.get_data_config()
    
    # Use command line arguments or config defaults
    trends = args.trends or data_config.get("trends", ["AI Tools", "Remote Work", "Sustainability"])
    periods = args.periods
    freq = data_config.get("synthetic", {}).get("freq", "W")
    noise_level = data_config.get("synthetic", {}).get("noise_level", 0.1)
    
    # Generate data
    generator = MarketTrendDataGenerator()
    data = generator.generate_trend_data(
        periods=periods,
        freq=freq,
        trends=trends,
        noise_level=noise_level
    )
    
    # Save data
    output_file = output_dir / "synthetic_trend_data.csv"
    data.to_csv(output_file)
    
    logger.info(f"Synthetic data saved to {output_file}")
    print(f"Generated synthetic data with {len(trends)} trends over {periods} periods")
    print(f"Data saved to: {output_file}")


def analyze_action(config_manager, args, output_dir):
    """Analyze market trends."""
    logger = logging.getLogger(__name__)
    logger.info("Analyzing market trends")
    
    # Load data
    if args.data_path:
        from src.data.trend_data import load_trend_data
        data = load_trend_data(args.data_path)
    else:
        # Generate sample data
        generator = MarketTrendDataGenerator()
        data = generator.generate_trend_data(periods=52)
    
    # Create visualizations
    visualizer = TrendVisualizer()
    
    # Plot trends
    visualizer.plot_trends(data, save_path=output_dir / "trend_analysis.png")
    
    # Plot growth analysis
    visualizer.plot_growth_analysis(data, save_path=output_dir / "growth_analysis.png")
    
    # Plot correlation matrix
    visualizer.plot_correlation_matrix(data, save_path=output_dir / "correlation_matrix.png")
    
    # Create interactive dashboard
    interactive_viz = InteractiveVisualizer()
    dashboard_fig = interactive_viz.create_dashboard(data)
    
    # Save interactive dashboard
    dashboard_path = output_dir / "interactive_dashboard.html"
    dashboard_fig.write_html(dashboard_path)
    
    logger.info(f"Analysis results saved to {output_dir}")
    print(f"Trend analysis completed. Results saved to: {output_dir}")


def forecast_action(config_manager, args, output_dir):
    """Perform forecasting."""
    logger = logging.getLogger(__name__)
    logger.info("Performing forecasting")
    
    # Load data
    if args.data_path:
        from src.data.trend_data import load_trend_data
        data = load_trend_data(args.data_path)
    else:
        # Generate sample data
        generator = MarketTrendDataGenerator()
        data = generator.generate_trend_data(periods=52)
    
    # Perform forecasting for each trend
    forecaster = MarketTrendForecaster()
    interactive_viz = InteractiveVisualizer()
    
    forecast_results = {}
    
    for trend_name in data.columns:
        logger.info(f"Forecasting {trend_name}")
        
        # Generate forecast
        results = forecaster.forecast_trend(
            data[trend_name],
            method=args.method,
            steps=args.forecast_steps
        )
        
        forecast_results[trend_name] = results
        
        # Create forecast plot
        forecast_fig = interactive_viz.create_interactive_forecast_plot(
            data[trend_name],
            results,
            f"Forecast for {trend_name}"
        )
        
        # Save forecast plot
        forecast_path = output_dir / f"{trend_name}_forecast.html"
        forecast_fig.write_html(forecast_path)
        
        # Save forecast data
        last_date = data.index[-1]
        forecast_index = pd.date_range(
            start=last_date + pd.Timedelta(weeks=1),
            periods=len(results['forecast']),
            freq=data.index.freq or 'W'
        )
        
        forecast_df = pd.DataFrame({
            'Date': forecast_index,
            'Forecast': results['forecast'],
            'Lower_Bound': results['lower_bound'],
            'Upper_Bound': results['upper_bound']
        })
        
        forecast_csv_path = output_dir / f"{trend_name}_forecast.csv"
        forecast_df.to_csv(forecast_csv_path, index=False)
    
    logger.info(f"Forecasting results saved to {output_dir}")
    print(f"Forecasting completed. Results saved to: {output_dir}")


def evaluate_action(config_manager, args, output_dir):
    """Evaluate models."""
    logger = logging.getLogger(__name__)
    logger.info("Evaluating models")
    
    # Load data
    if args.data_path:
        from src.data.trend_data import load_trend_data
        data = load_trend_data(args.data_path)
    else:
        # Generate sample data
        generator = MarketTrendDataGenerator()
        data = generator.generate_trend_data(periods=52)
    
    # Create forecasters
    forecaster = MarketTrendForecaster()
    forecasters = {
        'arima': forecaster.forecasters['arima'],
        'exponential_smoothing': forecaster.forecasters['exponential_smoothing']
    }
    
    # Run evaluation
    eval_results = evaluate_trend_analysis_pipeline(data, forecasters, test_size=12)
    
    # Save results
    leaderboard_path = output_dir / "model_leaderboard.csv"
    eval_results['leaderboard'].to_csv(leaderboard_path, index=False)
    
    # Save detailed results
    import json
    results_path = output_dir / "evaluation_results.json"
    with open(results_path, 'w') as f:
        # Convert numpy types to Python types for JSON serialization
        json_results = {}
        for key, value in eval_results.items():
            if isinstance(value, dict):
                json_results[key] = {k: float(v) if isinstance(v, (np.integer, np.floating)) else v 
                                   for k, v in value.items()}
            else:
                json_results[key] = value
        json.dump(json_results, f, indent=2, default=str)
    
    logger.info(f"Evaluation results saved to {output_dir}")
    print(f"Model evaluation completed. Results saved to: {output_dir}")
    print(f"Best model: {eval_results['best_model']['method']}")
    print(f"Best MAE: {eval_results['best_model']['mae']:.2f}")


def demo_action(config_manager, args, output_dir):
    """Run demo."""
    logger = logging.getLogger(__name__)
    logger.info("Running demo")
    
    print("Starting Market Trend Analysis Demo...")
    print("This will generate sample data and run a complete analysis pipeline.")
    
    # Generate sample data
    generator = MarketTrendDataGenerator()
    data = generator.generate_trend_data(periods=52)
    
    print(f"Generated data with {len(data.columns)} trends over {len(data)} periods")
    
    # Run complete analysis
    forecaster = MarketTrendForecaster()
    forecasters = {
        'arima': forecaster.forecasters['arima'],
        'exponential_smoothing': forecaster.forecasters['exponential_smoothing']
    }
    
    # Evaluate models
    eval_results = evaluate_trend_analysis_pipeline(data, forecasters, test_size=12)
    
    # Display results
    print("\n=== DEMO RESULTS ===")
    print(f"Best model: {eval_results['best_model']['method']}")
    print(f"Best MAE: {eval_results['best_model']['mae']:.2f}")
    print(f"Best RMSE: {eval_results['best_model']['rmse']:.2f}")
    print(f"Best MAPE: {eval_results['best_model']['mape']:.1f}%")
    
    print("\n=== TOP 3 MODELS ===")
    print(eval_results['leaderboard'].head(3)[['rank', 'method', 'mae', 'rmse', 'mape']].to_string(index=False))
    
    print("\n=== TREND ANALYSIS ===")
    for trend_name, metrics in eval_results['trend_metrics'].items():
        print(f"{trend_name}:")
        print(f"  Total Growth: {metrics['total_growth_pct']:.1f}%")
        print(f"  Volatility: {metrics['volatility_pct']:.1f}%")
        print(f"  Trend Strength: {metrics['trend_strength']:.2f}")
    
    print("\nDemo completed successfully!")
    print("To run the interactive demo, use: streamlit run demo/streamlit_app.py")


if __name__ == "__main__":
    main()

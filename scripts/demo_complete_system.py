#!/usr/bin/env python3
"""Complete Market Trend Analysis System Demo."""

import logging
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data.trend_data import MarketTrendDataGenerator
from src.forecasting.trend_forecaster import MarketTrendForecaster
from src.viz.trend_plots import TrendVisualizer, InteractiveVisualizer
from src.eval.trend_evaluator import evaluate_trend_analysis_pipeline
from src.eval.explainability import TrendExplainer, UncertaintyQuantifier, RiskAssessor
from src.utils.config import ConfigManager, setup_logging


def main():
    """Demonstrate the complete Market Trend Analysis system."""
    
    # Setup logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)
    
    print("=" * 80)
    print("🚀 MARKET TREND ANALYSIS SYSTEM - COMPLETE DEMO")
    print("=" * 80)
    print()
    
    # Load configuration
    config_manager = ConfigManager()
    setup_logging(config_manager)
    
    print("📊 STEP 1: DATA GENERATION")
    print("-" * 40)
    
    # Generate synthetic data
    generator = MarketTrendDataGenerator(seed=42)
    data = generator.generate_trend_data(
        periods=52,
        trends=["AI Tools", "Remote Work", "Sustainability", "E-commerce"],
        noise_level=0.1
    )
    
    print(f"✅ Generated data with {len(data.columns)} trends over {len(data)} periods")
    print(f"📈 Trends: {', '.join(data.columns)}")
    print(f"📅 Date range: {data.index[0].strftime('%Y-%m-%d')} to {data.index[-1].strftime('%Y-%m-%d')}")
    print()
    
    print("🔮 STEP 2: FORECASTING")
    print("-" * 40)
    
    # Perform forecasting
    forecaster = MarketTrendForecaster()
    forecast_results = {}
    
    for trend_name in data.columns:
        results = forecaster.forecast_trend(data[trend_name], steps=12)
        forecast_results[trend_name] = results
        
        print(f"📊 {trend_name}:")
        print(f"   Method: {results['method']}")
        print(f"   Trend Type: {results['trend_type']}")
        print(f"   Seasonality: {'Yes' if results['has_seasonality'] else 'No'}")
        print(f"   Forecast Range: {results['forecast'].min():.1f} - {results['forecast'].max():.1f}")
        print()
    
    print("🎯 STEP 3: MODEL EVALUATION")
    print("-" * 40)
    
    # Evaluate models
    forecasters = {
        'arima': forecaster.forecasters['arima'],
        'exponential_smoothing': forecaster.forecasters['exponential_smoothing']
    }
    
    eval_results = evaluate_trend_analysis_pipeline(data, forecasters, test_size=12)
    
    print("🏆 MODEL LEADERBOARD:")
    print(eval_results['leaderboard'][['rank', 'method', 'mae', 'rmse', 'mape']].head(3).to_string(index=False))
    print()
    
    best_model = eval_results['best_model']
    print(f"🥇 BEST MODEL: {best_model['method']}")
    print(f"   MAE: {best_model['mae']:.2f}")
    print(f"   RMSE: {best_model['rmse']:.2f}")
    print(f"   MAPE: {best_model['mape']:.1f}%")
    print()
    
    print("📈 STEP 4: TREND ANALYSIS")
    print("-" * 40)
    
    for trend_name, metrics in eval_results['trend_metrics'].items():
        print(f"📊 {trend_name}:")
        print(f"   Total Growth: {metrics['total_growth_pct']:.1f}%")
        print(f"   Volatility: {metrics['volatility_pct']:.1f}%")
        print(f"   Trend Strength: {metrics['trend_strength']:.2f}")
        print(f"   Current Value: {metrics['current_value']:.1f}")
        print()
    
    print("🔍 STEP 5: EXPLAINABILITY & RISK ASSESSMENT")
    print("-" * 40)
    
    # Explainability
    explainer = TrendExplainer()
    ai_tools_explanation = explainer.explain_trend(data['AI Tools'])
    
    print("🧠 TREND EXPLANATION (AI Tools):")
    top_features = list(ai_tools_explanation['trend_explanation'].keys())[:5]
    for i, feature in enumerate(top_features, 1):
        importance = ai_tools_explanation['trend_explanation'][feature]
        print(f"   {i}. {feature}: {importance:.3f}")
    print()
    
    # Uncertainty quantification
    quantifier = UncertaintyQuantifier()
    forecast = forecast_results['AI Tools']['forecast']
    lower, upper = quantifier.calculate_prediction_intervals(forecast, data['AI Tools'])
    
    print("📊 UNCERTAINTY QUANTIFICATION:")
    print(f"   Forecast Range: {forecast.min():.1f} - {forecast.max():.1f}")
    print(f"   Confidence Interval: {lower.mean():.1f} ± {(upper.mean() - lower.mean())/2:.1f}")
    print()
    
    # Risk assessment
    assessor = RiskAssessor()
    data_risks = assessor.assess_data_quality_risk(data['AI Tools'])
    model_risks = assessor.assess_model_risk(best_model)
    
    print("⚠️ RISK ASSESSMENT:")
    print(f"   Data Quality Risk: {data_risks['missing_data_risk']}")
    print(f"   Volatility Risk: {data_risks['volatility_risk']}")
    print(f"   Model Accuracy Risk: {model_risks['accuracy_risk']}")
    print(f"   Overall Model Risk: {model_risks['overall_model_risk']}")
    print()
    
    print("📊 STEP 6: BUSINESS METRICS")
    print("-" * 40)
    
    business_config = config_manager.get_business_config()
    
    print("💰 BUSINESS IMPACT:")
    print(f"   Service Level: {best_model.get('service_level_pct', 0):.1f}%")
    print(f"   Accuracy within 10%: {best_model.get('accuracy_within_10pct', 0):.1f}%")
    print(f"   Accuracy within 20%: {best_model.get('accuracy_within_20pct', 0):.1f}%")
    print(f"   Total Cost Impact: ${best_model.get('total_cost', 0):.2f}")
    print()
    
    print("🎨 STEP 7: VISUALIZATION")
    print("-" * 40)
    
    # Create visualizations
    visualizer = TrendVisualizer()
    interactive_viz = InteractiveVisualizer()
    
    print("📈 Creating visualizations...")
    
    # Save static plots
    visualizer.plot_trends(data, save_path="assets/plots/trend_analysis.png")
    visualizer.plot_growth_analysis(data, save_path="assets/plots/growth_analysis.png")
    visualizer.plot_correlation_matrix(data, save_path="assets/plots/correlation_matrix.png")
    
    # Create interactive dashboard
    dashboard_fig = interactive_viz.create_dashboard(data, forecast_results['AI Tools'])
    dashboard_fig.write_html("assets/plots/interactive_dashboard.html")
    
    print("✅ Visualizations saved to assets/plots/")
    print()
    
    print("📋 STEP 8: COMPLIANCE & GOVERNANCE")
    print("-" * 40)
    
    compliance_config = config_manager.get("compliance", {})
    
    print("🛡️ COMPLIANCE STATUS:")
    print(f"   Human Review Required: {compliance_config.get('governance', {}).get('require_human_review', True)}")
    print(f"   Audit Trail Enabled: {compliance_config.get('governance', {}).get('audit_trail', True)}")
    print(f"   Data Anonymization: {compliance_config.get('privacy', {}).get('anonymize_data', True)}")
    print(f"   Educational Purpose: {compliance_config.get('disclaimers', {}).get('educational_purpose', True)}")
    print()
    
    print("=" * 80)
    print("✅ MARKET TREND ANALYSIS SYSTEM DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print()
    
    print("🚀 NEXT STEPS:")
    print("1. Run interactive demo: streamlit run demo/streamlit_app.py")
    print("2. Explore generated visualizations in assets/plots/")
    print("3. Review compliance documentation in DISCLAIMER.md")
    print("4. Run tests: python -m pytest tests/ -v")
    print("5. Customize configuration in configs/config.yaml")
    print()
    
    print("⚠️ IMPORTANT REMINDER:")
    print("This tool is for research and educational purposes only.")
    print("All forecasts require human review before business use.")
    print("Never rely solely on automated predictions for critical decisions.")
    print()
    
    logger.info("Market Trend Analysis system demo completed successfully")


if __name__ == "__main__":
    main()

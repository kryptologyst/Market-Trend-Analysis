"""Streamlit demo for Market Trend Analysis."""

import logging
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.trend_data import MarketTrendDataGenerator, load_trend_data
from src.forecasting.trend_forecaster import MarketTrendForecaster
from src.viz.trend_plots import InteractiveVisualizer
from src.eval.trend_evaluator import TrendEvaluator, evaluate_trend_analysis_pipeline

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title="Market Trend Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .disclaimer {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
        color: #856404;
    }
    .metric-card {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">📈 Market Trend Analysis Dashboard</h1>', unsafe_allow_html=True)
    
    # Disclaimer
    st.markdown("""
    <div class="disclaimer">
        <strong>⚠️ IMPORTANT DISCLAIMER:</strong><br>
        This tool is for research and educational purposes only. It is NOT intended for automated decision-making 
        without human review. All forecasts and analyses should be interpreted by qualified professionals and 
        should not be used as the sole basis for business decisions.
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        
        # Data source selection
        data_source = st.selectbox(
            "Data Source",
            ["Generate Synthetic Data", "Upload CSV File"],
            help="Choose between synthetic data generation or uploading your own data"
        )
        
        if data_source == "Generate Synthetic Data":
            # Synthetic data parameters
            st.subheader("Synthetic Data Parameters")
            
            trends = st.multiselect(
                "Select Trends",
                ["AI Tools", "Remote Work", "Sustainability", "E-commerce", 
                 "Cryptocurrency", "Electric Vehicles", "Cloud Computing", "Cybersecurity"],
                default=["AI Tools", "Remote Work", "Sustainability"],
                help="Select which market trends to analyze"
            )
            
            periods = st.slider(
                "Number of Periods",
                min_value=12,
                max_value=104,
                value=52,
                help="Number of time periods to generate"
            )
            
            freq = st.selectbox(
                "Frequency",
                ["W", "D"],
                format_func=lambda x: "Weekly" if x == "W" else "Daily",
                help="Time series frequency"
            )
            
            noise_level = st.slider(
                "Noise Level",
                min_value=0.0,
                max_value=1.0,
                value=0.1,
                step=0.1,
                help="Amount of noise to add to the data"
            )
            
        else:
            # File upload
            st.subheader("Upload Data")
            uploaded_file = st.file_uploader(
                "Choose a CSV file",
                type="csv",
                help="Upload a CSV file with time series data"
            )
        
        # Analysis parameters
        st.subheader("Analysis Parameters")
        
        forecast_steps = st.slider(
            "Forecast Steps",
            min_value=1,
            max_value=24,
            value=12,
            help="Number of steps to forecast ahead"
        )
        
        forecast_method = st.selectbox(
            "Forecasting Method",
            ["auto", "arima", "exponential_smoothing"],
            help="Choose forecasting method or let the system decide automatically"
        )
        
        confidence_level = st.selectbox(
            "Confidence Level",
            [0.90, 0.95, 0.99],
            format_func=lambda x: f"{int(x*100)}%",
            help="Confidence level for prediction intervals"
        )
    
    # Main content
    if data_source == "Generate Synthetic Data":
        if not trends:
            st.warning("Please select at least one trend to analyze.")
            return
            
        # Generate synthetic data
        with st.spinner("Generating synthetic data..."):
            generator = MarketTrendDataGenerator()
            data = generator.generate_trend_data(
                periods=periods,
                freq=freq,
                trends=trends,
                noise_level=noise_level
            )
    else:
        if uploaded_file is None:
            st.warning("Please upload a CSV file to continue.")
            return
            
        # Load uploaded data
        with st.spinner("Loading data..."):
            try:
                data = pd.read_csv(uploaded_file, index_col=0, parse_dates=True)
            except Exception as e:
                st.error(f"Error loading file: {e}")
                return
    
    # Display data info
    st.subheader("📊 Data Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Number of Trends", len(data.columns))
    
    with col2:
        st.metric("Data Points", len(data))
    
    with col3:
        st.metric("Date Range", f"{data.index[0].strftime('%Y-%m-%d')} to {data.index[-1].strftime('%Y-%m-%d')}")
    
    with col4:
        st.metric("Frequency", data.index.freq or "Irregular")
    
    # Show data preview
    st.subheader("📋 Data Preview")
    st.dataframe(data.head(10))
    
    # Trend Analysis
    st.subheader("📈 Trend Analysis")
    
    # Create interactive plot
    interactive_viz = InteractiveVisualizer()
    fig = interactive_viz.create_interactive_trend_plot(data)
    st.plotly_chart(fig, use_container_width=True)
    
    # Calculate trend metrics
    evaluator = TrendEvaluator()
    trend_metrics = evaluator.calculate_trend_analysis_metrics(data)
    
    # Display trend metrics
    st.subheader("📊 Trend Metrics")
    
    for trend_name, metrics in trend_metrics.items():
        with st.expander(f"📈 {trend_name}"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Growth", f"{metrics['total_growth_pct']:.1f}%")
                st.metric("Volatility", f"{metrics['volatility_pct']:.1f}%")
            
            with col2:
                st.metric("Current Value", f"{metrics['current_value']:.1f}")
                st.metric("Trend Strength", f"{metrics['trend_strength']:.2f}")
            
            with col3:
                st.metric("Peak Count", metrics['peak_count'])
                st.metric("Seasonal Strength", f"{metrics['seasonal_strength']:.2f}")
    
    # Forecasting
    st.subheader("🔮 Forecasting")
    
    # Select trend for forecasting
    selected_trend = st.selectbox(
        "Select Trend for Forecasting",
        data.columns,
        help="Choose which trend to forecast"
    )
    
    if selected_trend:
        # Perform forecasting
        with st.spinner("Generating forecast..."):
            forecaster = MarketTrendForecaster()
            forecast_results = forecaster.forecast_trend(
                data[selected_trend],
                method=forecast_method,
                steps=forecast_steps,
                confidence_level=confidence_level
            )
        
        # Display forecast results
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Forecast Method", forecast_results['method'].replace('_', ' ').title())
        
        with col2:
            st.metric("Trend Type", forecast_results['trend_type'].title())
        
        with col3:
            st.metric("Has Seasonality", "Yes" if forecast_results['has_seasonality'] else "No")
        
        # Create forecast plot
        forecast_fig = interactive_viz.create_interactive_forecast_plot(
            data[selected_trend],
            forecast_results,
            f"Forecast for {selected_trend}"
        )
        st.plotly_chart(forecast_fig, use_container_width=True)
        
        # Display forecast values
        st.subheader("📋 Forecast Values")
        
        # Create forecast dataframe
        last_date = data.index[-1]
        forecast_index = pd.date_range(
            start=last_date + pd.Timedelta(weeks=1),
            periods=len(forecast_results['forecast']),
            freq=data.index.freq or 'W'
        )
        
        forecast_df = pd.DataFrame({
            'Date': forecast_index,
            'Forecast': forecast_results['forecast'],
            'Lower Bound': forecast_results['lower_bound'],
            'Upper Bound': forecast_results['upper_bound']
        })
        
        st.dataframe(forecast_df)
        
        # Download forecast data
        csv = forecast_df.to_csv(index=False)
        st.download_button(
            label="Download Forecast Data",
            data=csv,
            file_name=f"{selected_trend}_forecast.csv",
            mime="text/csv"
        )
    
    # Model Evaluation
    st.subheader("🎯 Model Evaluation")
    
    if st.button("Run Model Evaluation", help="Evaluate different forecasting models"):
        with st.spinner("Running model evaluation..."):
            # Create forecasters
            forecaster = MarketTrendForecaster()
            forecasters = {
                'arima': forecaster.forecasters['arima'],
                'exponential_smoothing': forecaster.forecasters['exponential_smoothing']
            }
            
            # Run evaluation
            eval_results = evaluate_trend_analysis_pipeline(data, forecasters, test_size=12)
            
            # Display results
            st.subheader("🏆 Model Leaderboard")
            st.dataframe(eval_results['leaderboard'])
            
            # Display best model
            st.subheader("🥇 Best Model")
            best_model = eval_results['best_model']
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Method", best_model['method'])
            
            with col2:
                st.metric("MAE", f"{best_model['mae']:.2f}")
            
            with col3:
                st.metric("RMSE", f"{best_model['rmse']:.2f}")
            
            with col4:
                st.metric("MAPE", f"{best_model['mape']:.1f}%")
    
    # Dashboard
    st.subheader("📊 Comprehensive Dashboard")
    
    if st.button("Generate Dashboard", help="Create a comprehensive analysis dashboard"):
        with st.spinner("Generating dashboard..."):
            # Create dashboard
            dashboard_fig = interactive_viz.create_dashboard(data, forecast_results if 'forecast_results' in locals() else None)
            st.plotly_chart(dashboard_fig, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.9rem;">
        <p>Market Trend Analysis Tool | For Research & Educational Purposes Only</p>
        <p>⚠️ Not for automated decision-making without human review</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

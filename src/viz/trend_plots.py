"""Visualization module for market trend analysis."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import seaborn as sns

logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class TrendVisualizer:
    """Visualize market trends and forecasting results."""
    
    def __init__(self, figsize: tuple = (12, 8)) -> None:
        """Initialize trend visualizer.
        
        Args:
            figsize: Default figure size for matplotlib plots.
        """
        self.figsize = figsize
        
    def plot_trends(
        self,
        data: pd.DataFrame,
        title: str = "Market Trend Analysis",
        save_path: Optional[Union[str, Path]] = None
    ) -> None:
        """Plot multiple market trends.
        
        Args:
            data: DataFrame with trend data.
            title: Plot title.
            save_path: Path to save the plot.
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        for column in data.columns:
            ax.plot(data.index, data[column], marker='o', label=column, linewidth=2)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Search/Mention Volume', fontsize=12)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # Rotate x-axis labels
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_forecast(
        self,
        historical_data: pd.Series,
        forecast_results: Dict[str, Any],
        title: str = "Market Trend Forecast",
        save_path: Optional[Union[str, Path]] = None
    ) -> None:
        """Plot forecast results with confidence intervals.
        
        Args:
            historical_data: Historical time series data.
            forecast_results: Dictionary with forecast results.
            title: Plot title.
            save_path: Path to save the plot.
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Plot historical data
        ax.plot(historical_data.index, historical_data.values, 
                label='Historical', color='blue', linewidth=2)
        
        # Create forecast index
        last_date = historical_data.index[-1]
        if isinstance(last_date, pd.Timestamp):
            freq = historical_data.index.freq or 'W'
            forecast_index = pd.date_range(
                start=last_date + pd.Timedelta(weeks=1),
                periods=len(forecast_results['forecast']),
                freq=freq
            )
        else:
            forecast_index = range(len(historical_data), 
                                 len(historical_data) + len(forecast_results['forecast']))
        
        # Plot forecast
        ax.plot(forecast_index, forecast_results['forecast'], 
                label='Forecast', color='red', linewidth=2, linestyle='--')
        
        # Plot confidence intervals
        ax.fill_between(forecast_index, 
                       forecast_results['lower_bound'],
                       forecast_results['upper_bound'],
                       alpha=0.3, color='red', label='Confidence Interval')
        
        ax.set_title(f"{title} ({forecast_results['method']})", 
                    fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Search/Mention Volume', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Forecast plot saved to {save_path}")
        
        plt.show()
    
    def plot_growth_analysis(
        self,
        data: pd.DataFrame,
        window: int = 4,
        save_path: Optional[Union[str, Path]] = None
    ) -> None:
        """Plot growth rate analysis.
        
        Args:
            data: DataFrame with trend data.
            window: Window size for rolling growth calculation.
            save_path: Path to save the plot.
        """
        fig, axes = plt.subplots(2, 1, figsize=(self.figsize[0], self.figsize[1] * 1.5))
        
        # Plot original data
        for column in data.columns:
            axes[0].plot(data.index, data[column], label=column, linewidth=2)
        
        axes[0].set_title('Original Trend Data', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Volume', fontsize=12)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot growth rates
        for column in data.columns:
            rolling_mean = data[column].rolling(window=window).mean()
            growth_rate = rolling_mean.pct_change() * 100
            axes[1].plot(data.index, growth_rate, label=f'{column} Growth Rate', linewidth=2)
        
        axes[1].set_title(f'Rolling Growth Rate (Window: {window})', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Date', fontsize=12)
        axes[1].set_ylabel('Growth Rate (%)', fontsize=12)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Growth analysis plot saved to {save_path}")
        
        plt.show()
    
    def plot_correlation_matrix(
        self,
        data: pd.DataFrame,
        save_path: Optional[Union[str, Path]] = None
    ) -> None:
        """Plot correlation matrix of trends.
        
        Args:
            data: DataFrame with trend data.
            save_path: Path to save the plot.
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        
        correlation_matrix = data.corr()
        
        # Create heatmap
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, ax=ax, cbar_kws={'shrink': 0.8})
        
        ax.set_title('Trend Correlation Matrix', fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Correlation matrix saved to {save_path}")
        
        plt.show()
    
    def plot_anomaly_detection(
        self,
        data: pd.Series,
        anomalies: pd.Series,
        title: str = "Anomaly Detection",
        save_path: Optional[Union[str, Path]] = None
    ) -> None:
        """Plot anomaly detection results.
        
        Args:
            data: Time series data.
            anomalies: Boolean series indicating anomalies.
            title: Plot title.
            save_path: Path to save the plot.
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Plot normal data
        normal_data = data[~anomalies]
        ax.plot(normal_data.index, normal_data.values, 
                color='blue', label='Normal', linewidth=2)
        
        # Plot anomalies
        anomaly_data = data[anomalies]
        ax.scatter(anomaly_data.index, anomaly_data.values, 
                  color='red', s=100, label='Anomalies', zorder=5)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Value', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Anomaly detection plot saved to {save_path}")
        
        plt.show()


class InteractiveVisualizer:
    """Interactive visualizations using Plotly."""
    
    def __init__(self) -> None:
        """Initialize interactive visualizer."""
        pass
    
    def create_interactive_trend_plot(
        self,
        data: pd.DataFrame,
        title: str = "Interactive Market Trend Analysis"
    ) -> go.Figure:
        """Create interactive trend plot.
        
        Args:
            data: DataFrame with trend data.
            title: Plot title.
            
        Returns:
            Plotly figure object.
        """
        fig = go.Figure()
        
        for column in data.columns:
            fig.add_trace(go.Scatter(
                x=data.index,
                y=data[column],
                mode='lines+markers',
                name=column,
                line=dict(width=3),
                marker=dict(size=6)
            ))
        
        fig.update_layout(
            title=dict(text=title, font=dict(size=20)),
            xaxis_title="Date",
            yaxis_title="Search/Mention Volume",
            hovermode='x unified',
            template='plotly_white',
            width=1000,
            height=600
        )
        
        return fig
    
    def create_interactive_forecast_plot(
        self,
        historical_data: pd.Series,
        forecast_results: Dict[str, Any],
        title: str = "Interactive Market Trend Forecast"
    ) -> go.Figure:
        """Create interactive forecast plot.
        
        Args:
            historical_data: Historical time series data.
            forecast_results: Dictionary with forecast results.
            title: Plot title.
            
        Returns:
            Plotly figure object.
        """
        fig = go.Figure()
        
        # Add historical data
        fig.add_trace(go.Scatter(
            x=historical_data.index,
            y=historical_data.values,
            mode='lines+markers',
            name='Historical',
            line=dict(color='blue', width=3),
            marker=dict(size=6)
        ))
        
        # Create forecast index
        last_date = historical_data.index[-1]
        if isinstance(last_date, pd.Timestamp):
            freq = historical_data.index.freq or 'W'
            forecast_index = pd.date_range(
                start=last_date + pd.Timedelta(weeks=1),
                periods=len(forecast_results['forecast']),
                freq=freq
            )
        else:
            forecast_index = range(len(historical_data), 
                                 len(historical_data) + len(forecast_results['forecast']))
        
        # Add forecast
        fig.add_trace(go.Scatter(
            x=forecast_index,
            y=forecast_results['forecast'],
            mode='lines+markers',
            name='Forecast',
            line=dict(color='red', width=3, dash='dash'),
            marker=dict(size=6)
        ))
        
        # Add confidence interval
        fig.add_trace(go.Scatter(
            x=list(forecast_index) + list(forecast_index)[::-1],
            y=list(forecast_results['upper_bound']) + list(forecast_results['lower_bound'])[::-1],
            fill='tonexty',
            fillcolor='rgba(255,0,0,0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            name='Confidence Interval',
            hoverinfo="skip"
        ))
        
        fig.update_layout(
            title=dict(text=f"{title} ({forecast_results['method']})", font=dict(size=20)),
            xaxis_title="Date",
            yaxis_title="Search/Mention Volume",
            hovermode='x unified',
            template='plotly_white',
            width=1000,
            height=600
        )
        
        return fig
    
    def create_dashboard(
        self,
        data: pd.DataFrame,
        forecast_results: Optional[Dict[str, Any]] = None
    ) -> go.Figure:
        """Create comprehensive dashboard.
        
        Args:
            data: DataFrame with trend data.
            forecast_results: Optional forecast results.
            
        Returns:
            Plotly figure object with subplots.
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Trend Overview', 'Growth Rates', 'Correlation Matrix', 'Forecast'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Trend overview
        for column in data.columns:
            fig.add_trace(
                go.Scatter(x=data.index, y=data[column], name=column, mode='lines+markers'),
                row=1, col=1
            )
        
        # Growth rates
        for column in data.columns:
            rolling_mean = data[column].rolling(window=4).mean()
            growth_rate = rolling_mean.pct_change() * 100
            fig.add_trace(
                go.Scatter(x=data.index, y=growth_rate, name=f'{column} Growth', mode='lines'),
                row=1, col=2
            )
        
        # Correlation heatmap
        correlation_matrix = data.corr()
        fig.add_trace(
            go.Heatmap(z=correlation_matrix.values, 
                      x=correlation_matrix.columns,
                      y=correlation_matrix.columns,
                      colorscale='RdBu',
                      zmid=0),
            row=2, col=1
        )
        
        # Forecast (if available)
        if forecast_results:
            # Add historical data
            fig.add_trace(
                go.Scatter(x=data.index, y=data.iloc[:, 0], name='Historical', mode='lines'),
                row=2, col=2
            )
            
            # Add forecast
            last_date = data.index[-1]
            forecast_index = pd.date_range(
                start=last_date + pd.Timedelta(weeks=1),
                periods=len(forecast_results['forecast']),
                freq='W'
            )
            fig.add_trace(
                go.Scatter(x=forecast_index, y=forecast_results['forecast'], 
                          name='Forecast', mode='lines', line=dict(dash='dash')),
                row=2, col=2
            )
        
        fig.update_layout(
            title="Market Trend Analysis Dashboard",
            height=800,
            showlegend=True,
            template='plotly_white'
        )
        
        return fig


def save_plotly_figure(fig: go.Figure, file_path: Union[str, Path]) -> None:
    """Save Plotly figure to file.
    
    Args:
        fig: Plotly figure object.
        file_path: Path to save the figure.
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    if file_path.suffix == '.html':
        fig.write_html(file_path)
    elif file_path.suffix == '.png':
        fig.write_image(file_path)
    elif file_path.suffix == '.pdf':
        fig.write_image(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    logger.info(f"Plotly figure saved to {file_path}")


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Generate sample data
    from src.data.trend_data import MarketTrendDataGenerator
    
    generator = MarketTrendDataGenerator()
    data = generator.generate_trend_data(periods=52)
    
    # Create visualizations
    visualizer = TrendVisualizer()
    visualizer.plot_trends(data, title="Sample Market Trends")
    
    # Create interactive plot
    interactive_viz = InteractiveVisualizer()
    fig = interactive_viz.create_interactive_trend_plot(data)
    fig.show()

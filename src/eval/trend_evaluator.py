"""Evaluation module for market trend analysis."""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import warnings

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)


class TrendEvaluator:
    """Evaluate market trend analysis models and forecasts."""
    
    def __init__(self) -> None:
        """Initialize trend evaluator."""
        pass
    
    def calculate_forecast_metrics(
        self,
        actual: pd.Series,
        predicted: pd.Series,
        method_name: str = "Unknown"
    ) -> Dict[str, float]:
        """Calculate comprehensive forecast evaluation metrics.
        
        Args:
            actual: Actual values.
            predicted: Predicted values.
            method_name: Name of the forecasting method.
            
        Returns:
            Dictionary with evaluation metrics.
        """
        # Basic metrics
        mae = mean_absolute_error(actual, predicted)
        mse = mean_squared_error(actual, predicted)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((actual - predicted) / actual)) * 100
        
        # Additional metrics
        r2 = r2_score(actual, predicted)
        
        # Symmetric MAPE (sMAPE) - handles zero values better
        smape = np.mean(2 * np.abs(actual - predicted) / (np.abs(actual) + np.abs(predicted))) * 100
        
        # Mean Absolute Scaled Error (MASE)
        naive_forecast = actual.shift(1).dropna()
        naive_actual = actual.iloc[1:]
        naive_mae = mean_absolute_error(naive_actual, naive_forecast)
        mase = mae / naive_mae if naive_mae > 0 else np.inf
        
        # Directional accuracy
        actual_direction = np.sign(actual.diff().dropna())
        predicted_direction = np.sign(predicted.diff().dropna())
        directional_accuracy = np.mean(actual_direction == predicted_direction) * 100
        
        return {
            'method': method_name,
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'mape': mape,
            'smape': smape,
            'mase': mase,
            'r2': r2,
            'directional_accuracy': directional_accuracy
        }
    
    def calculate_trend_analysis_metrics(
        self,
        data: pd.DataFrame,
        window: int = 4
    ) -> Dict[str, Any]:
        """Calculate trend analysis metrics.
        
        Args:
            data: DataFrame with trend data.
            window: Window size for rolling calculations.
            
        Returns:
            Dictionary with trend analysis metrics.
        """
        metrics = {}
        
        for column in data.columns:
            series = data[column]
            
            # Growth metrics
            total_growth = (series.iloc[-1] - series.iloc[0]) / series.iloc[0] * 100
            avg_growth_rate = series.pct_change().mean() * 100
            volatility = series.pct_change().std() * 100
            
            # Trend strength
            x = np.arange(len(series))
            slope, _ = np.polyfit(x, series.values, 1)
            trend_strength = abs(slope) * len(series) / series.std()
            
            # Peak and trough analysis
            rolling_max = series.rolling(window=window).max()
            rolling_min = series.rolling(window=window).min()
            peak_count = (series == rolling_max).sum()
            trough_count = (series == rolling_min).sum()
            
            # Seasonality detection
            if len(series) > 12:
                try:
                    from statsmodels.tsa.seasonal import seasonal_decompose
                    decomposition = seasonal_decompose(series, model='additive', period=min(12, len(series)//2))
                    seasonal_strength = decomposition.seasonal.std() / series.std()
                except Exception:
                    seasonal_strength = 0
            else:
                seasonal_strength = 0
            
            metrics[column] = {
                'total_growth_pct': total_growth,
                'avg_growth_rate_pct': avg_growth_rate,
                'volatility_pct': volatility,
                'trend_strength': trend_strength,
                'peak_count': peak_count,
                'trough_count': trough_count,
                'seasonal_strength': seasonal_strength,
                'current_value': series.iloc[-1],
                'max_value': series.max(),
                'min_value': series.min(),
                'mean_value': series.mean(),
                'std_value': series.std()
            }
        
        return metrics
    
    def cross_validate_forecast(
        self,
        data: pd.Series,
        forecaster,
        n_splits: int = 5,
        test_size: int = 12
    ) -> Dict[str, List[float]]:
        """Perform time series cross-validation.
        
        Args:
            data: Time series data.
            forecaster: Forecaster object with fit and predict methods.
            n_splits: Number of cross-validation splits.
            test_size: Size of test set for each split.
            
        Returns:
            Dictionary with cross-validation results.
        """
        tscv = TimeSeriesSplit(n_splits=n_splits)
        
        metrics = {
            'mae': [],
            'rmse': [],
            'mape': [],
            'r2': []
        }
        
        for train_idx, test_idx in tscv.split(data):
            train_data = data.iloc[train_idx]
            test_data = data.iloc[test_idx]
            
            # Fit and predict
            forecaster.fit(train_data)
            predictions = forecaster.predict(len(test_data))
            
            # Calculate metrics
            mae = mean_absolute_error(test_data, predictions)
            rmse = np.sqrt(mean_squared_error(test_data, predictions))
            mape = np.mean(np.abs((test_data - predictions) / test_data)) * 100
            r2 = r2_score(test_data, predictions)
            
            metrics['mae'].append(mae)
            metrics['rmse'].append(rmse)
            metrics['mape'].append(mape)
            metrics['r2'].append(r2)
        
        return metrics
    
    def create_leaderboard(
        self,
        results: List[Dict[str, Any]],
        metric: str = 'mae',
        ascending: bool = True
    ) -> pd.DataFrame:
        """Create a leaderboard from evaluation results.
        
        Args:
            results: List of evaluation result dictionaries.
            metric: Primary metric for ranking.
            ascending: Whether to sort in ascending order.
            
        Returns:
            DataFrame with leaderboard.
        """
        df = pd.DataFrame(results)
        
        # Sort by primary metric
        df = df.sort_values(metric, ascending=ascending)
        
        # Add rank
        df['rank'] = range(1, len(df) + 1)
        
        # Reorder columns
        columns = ['rank', 'method'] + [col for col in df.columns if col not in ['rank', 'method']]
        df = df[columns]
        
        return df
    
    def calculate_business_metrics(
        self,
        forecast_results: Dict[str, Any],
        actual_data: pd.Series,
        cost_per_unit: float = 1.0,
        revenue_per_unit: float = 2.0
    ) -> Dict[str, float]:
        """Calculate business-relevant metrics.
        
        Args:
            forecast_results: Dictionary with forecast results.
            actual_data: Actual values for comparison.
            cost_per_unit: Cost per unit for inventory planning.
            revenue_per_unit: Revenue per unit.
            
        Returns:
            Dictionary with business metrics.
        """
        forecast = forecast_results['forecast']
        
        # Inventory planning metrics
        overstock_cost = np.sum(np.maximum(forecast - actual_data, 0)) * cost_per_unit
        understock_cost = np.sum(np.maximum(actual_data - forecast, 0)) * revenue_per_unit
        total_cost = overstock_cost + understock_cost
        
        # Service level
        service_level = np.mean(forecast >= actual_data * 0.9) * 100
        
        # Forecast accuracy for business planning
        accuracy_within_10pct = np.mean(np.abs(forecast - actual_data) / actual_data <= 0.1) * 100
        accuracy_within_20pct = np.mean(np.abs(forecast - actual_data) / actual_data <= 0.2) * 100
        
        return {
            'overstock_cost': overstock_cost,
            'understock_cost': understock_cost,
            'total_cost': total_cost,
            'service_level_pct': service_level,
            'accuracy_within_10pct': accuracy_within_10pct,
            'accuracy_within_20pct': accuracy_within_20pct
        }


class ModelComparison:
    """Compare different forecasting models."""
    
    def __init__(self) -> None:
        """Initialize model comparison."""
        self.results = []
    
    def add_model_result(self, result: Dict[str, Any]) -> None:
        """Add a model result to comparison.
        
        Args:
            result: Dictionary with model evaluation results.
        """
        self.results.append(result)
    
    def get_best_model(self, metric: str = 'mae', ascending: bool = True) -> Dict[str, Any]:
        """Get the best performing model.
        
        Args:
            metric: Metric to use for comparison.
            ascending: Whether lower values are better.
            
        Returns:
            Best model result.
        """
        if not self.results:
            raise ValueError("No results available for comparison")
        
        sorted_results = sorted(self.results, key=lambda x: x[metric], reverse=not ascending)
        return sorted_results[0]
    
    def get_comparison_summary(self) -> pd.DataFrame:
        """Get summary comparison of all models.
        
        Returns:
            DataFrame with model comparison summary.
        """
        if not self.results:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.results)
        
        # Calculate relative performance
        for metric in ['mae', 'rmse', 'mape']:
            if metric in df.columns:
                best_value = df[metric].min()
                df[f'{metric}_relative'] = df[metric] / best_value
        
        return df
    
    def plot_comparison(
        self,
        metrics: List[str] = ['mae', 'rmse', 'mape'],
        save_path: Optional[str] = None
    ) -> None:
        """Plot model comparison.
        
        Args:
            metrics: List of metrics to plot.
            save_path: Path to save the plot.
        """
        if not self.results:
            logger.warning("No results available for plotting")
            return
        
        import matplotlib.pyplot as plt
        
        df = pd.DataFrame(self.results)
        
        fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 5))
        if len(metrics) == 1:
            axes = [axes]
        
        for i, metric in enumerate(metrics):
            if metric in df.columns:
                df.plot(x='method', y=metric, kind='bar', ax=axes[i], legend=False)
                axes[i].set_title(f'{metric.upper()} Comparison')
                axes[i].set_ylabel(metric.upper())
                axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Comparison plot saved to {save_path}")
        
        plt.show()


def evaluate_trend_analysis_pipeline(
    data: pd.DataFrame,
    forecasters: Dict[str, Any],
    test_size: int = 12
) -> Dict[str, Any]:
    """Evaluate a complete trend analysis pipeline.
    
    Args:
        data: DataFrame with trend data.
        forecasters: Dictionary of forecaster objects.
        test_size: Size of test set.
        
    Returns:
        Dictionary with comprehensive evaluation results.
    """
    evaluator = TrendEvaluator()
    comparison = ModelComparison()
    
    # Calculate trend analysis metrics
    trend_metrics = evaluator.calculate_trend_analysis_metrics(data)
    
    # Evaluate each forecaster
    forecast_results = {}
    
    for trend_name in data.columns:
        trend_data = data[trend_name]
        
        # Split data
        train_data = trend_data.iloc[:-test_size]
        test_data = trend_data.iloc[-test_size:]
        
        trend_results = {}
        
        for forecaster_name, forecaster in forecasters.items():
            try:
                # Fit and predict
                forecaster.fit(train_data)
                predictions = forecaster.predict(test_size)
                
                # Calculate metrics
                metrics = evaluator.calculate_forecast_metrics(
                    test_data, predictions, f"{forecaster_name}_{trend_name}"
                )
                
                # Calculate business metrics
                business_metrics = evaluator.calculate_business_metrics(
                    {'forecast': predictions}, test_data
                )
                
                # Combine metrics
                combined_metrics = {**metrics, **business_metrics}
                trend_results[forecaster_name] = combined_metrics
                
                # Add to comparison
                comparison.add_model_result(combined_metrics)
                
            except Exception as e:
                logger.error(f"Error evaluating {forecaster_name} on {trend_name}: {e}")
                trend_results[forecaster_name] = None
        
        forecast_results[trend_name] = trend_results
    
    # Create leaderboard
    leaderboard = evaluator.create_leaderboard(comparison.results)
    
    return {
        'trend_metrics': trend_metrics,
        'forecast_results': forecast_results,
        'leaderboard': leaderboard,
        'best_model': comparison.get_best_model(),
        'comparison_summary': comparison.get_comparison_summary()
    }


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Generate sample data
    from src.data.trend_data import MarketTrendDataGenerator
    from src.forecasting.trend_forecaster import MarketTrendForecaster
    
    generator = MarketTrendDataGenerator()
    data = generator.generate_trend_data(periods=52)
    
    # Create forecasters
    forecaster = MarketTrendForecaster()
    forecasters = {
        'arima': forecaster.forecasters['arima'],
        'exponential_smoothing': forecaster.forecasters['exponential_smoothing']
    }
    
    # Evaluate pipeline
    results = evaluate_trend_analysis_pipeline(data, forecasters)
    
    print("Evaluation Results:")
    print(f"Best model: {results['best_model']['method']}")
    print(f"Best MAE: {results['best_model']['mae']:.2f}")
    print(f"Best RMSE: {results['best_model']['rmse']:.2f}")
    
    print("\nLeaderboard:")
    print(results['leaderboard'].head())

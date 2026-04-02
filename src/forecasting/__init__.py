"""Forecasting module for market trend analysis."""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
import warnings

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)


class BaseForecaster(ABC):
    """Abstract base class for trend forecasters."""
    
    @abstractmethod
    def fit(self, data: pd.Series) -> "BaseForecaster":
        """Fit the forecaster to the data.
        
        Args:
            data: Time series data to fit.
            
        Returns:
            Self for method chaining.
        """
        pass
    
    @abstractmethod
    def predict(self, steps: int) -> pd.Series:
        """Make predictions.
        
        Args:
            steps: Number of steps ahead to predict.
            
        Returns:
            Predicted values.
        """
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information.
        
        Returns:
            Dictionary with model information.
        """
        pass


class ARIMAForecaster(BaseForecaster):
    """ARIMA-based forecaster for market trends."""
    
    def __init__(self, order: Tuple[int, int, int] = (1, 1, 1)) -> None:
        """Initialize ARIMA forecaster.
        
        Args:
            order: ARIMA order (p, d, q).
        """
        self.order = order
        self.model = None
        self.fitted_model = None
        
    def fit(self, data: pd.Series) -> "ARIMAForecaster":
        """Fit ARIMA model to data.
        
        Args:
            data: Time series data to fit.
            
        Returns:
            Self for method chaining.
        """
        try:
            self.model = ARIMA(data, order=self.order)
            self.fitted_model = self.model.fit()
            logger.info(f"ARIMA model fitted with order {self.order}")
        except Exception as e:
            logger.error(f"Error fitting ARIMA model: {e}")
            # Fallback to simpler model
            self.order = (1, 1, 0)
            self.model = ARIMA(data, order=self.order)
            self.fitted_model = self.model.fit()
            
        return self
    
    def predict(self, steps: int) -> pd.Series:
        """Make ARIMA predictions.
        
        Args:
            steps: Number of steps ahead to predict.
            
        Returns:
            Predicted values with confidence intervals.
        """
        if self.fitted_model is None:
            raise ValueError("Model must be fitted before making predictions")
            
        forecast = self.fitted_model.forecast(steps=steps)
        return forecast
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get ARIMA model information.
        
        Returns:
            Dictionary with model information.
        """
        if self.fitted_model is None:
            return {"model": "ARIMA", "fitted": False}
            
        return {
            "model": "ARIMA",
            "order": self.order,
            "aic": self.fitted_model.aic,
            "bic": self.fitted_model.bic,
            "fitted": True,
            "summary": str(self.fitted_model.summary())
        }


class ExponentialSmoothingForecaster(BaseForecaster):
    """Exponential smoothing forecaster for market trends."""
    
    def __init__(self, trend: str = "add", seasonal: Optional[str] = None) -> None:
        """Initialize exponential smoothing forecaster.
        
        Args:
            trend: Type of trend component.
            seasonal: Type of seasonal component.
        """
        self.trend = trend
        self.seasonal = seasonal
        self.model = None
        self.fitted_model = None
        
    def fit(self, data: pd.Series) -> "ExponentialSmoothingForecaster":
        """Fit exponential smoothing model to data.
        
        Args:
            data: Time series data to fit.
            
        Returns:
            Self for method chaining.
        """
        try:
            self.model = ExponentialSmoothing(
                data,
                trend=self.trend,
                seasonal=self.seasonal,
                seasonal_periods=min(12, len(data) // 2) if self.seasonal else None
            )
            self.fitted_model = self.model.fit()
            logger.info(f"Exponential smoothing model fitted")
        except Exception as e:
            logger.error(f"Error fitting exponential smoothing model: {e}")
            # Fallback to simple exponential smoothing
            self.model = ExponentialSmoothing(data)
            self.fitted_model = self.model.fit()
            
        return self
    
    def predict(self, steps: int) -> pd.Series:
        """Make exponential smoothing predictions.
        
        Args:
            steps: Number of steps ahead to predict.
            
        Returns:
            Predicted values.
        """
        if self.fitted_model is None:
            raise ValueError("Model must be fitted before making predictions")
            
        forecast = self.fitted_model.forecast(steps=steps)
        return forecast
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get exponential smoothing model information.
        
        Returns:
            Dictionary with model information.
        """
        if self.fitted_model is None:
            return {"model": "ExponentialSmoothing", "fitted": False}
            
        return {
            "model": "ExponentialSmoothing",
            "trend": self.trend,
            "seasonal": self.seasonal,
            "aic": self.fitted_model.aic,
            "fitted": True
        }


class TrendAnalyzer:
    """Analyze market trends and detect patterns."""
    
    def __init__(self) -> None:
        """Initialize trend analyzer."""
        self.scaler = StandardScaler()
        
    def detect_trend_type(self, data: pd.Series) -> str:
        """Detect the type of trend in the data.
        
        Args:
            data: Time series data.
            
        Returns:
            Trend type ('increasing', 'decreasing', 'stable', 'cyclical').
        """
        # Calculate linear trend
        x = np.arange(len(data))
        slope, _ = np.polyfit(x, data.values, 1)
        
        # Calculate trend strength
        trend_strength = abs(slope) * len(data) / data.std()
        
        if trend_strength > 0.5:
            return "increasing" if slope > 0 else "decreasing"
        else:
            # Check for cyclical patterns
            if len(data) > 12:
                decomposition = seasonal_decompose(data, model='additive', period=min(12, len(data)//2))
                seasonal_strength = decomposition.seasonal.std() / data.std()
                if seasonal_strength > 0.3:
                    return "cyclical"
            return "stable"
    
    def detect_seasonality(self, data: pd.Series, period: int = 12) -> bool:
        """Detect if data has seasonal patterns.
        
        Args:
            data: Time series data.
            period: Period to check for seasonality.
            
        Returns:
            True if seasonal patterns detected.
        """
        if len(data) < 2 * period:
            return False
            
        try:
            decomposition = seasonal_decompose(data, model='additive', period=period)
            seasonal_strength = decomposition.seasonal.std() / data.std()
            return seasonal_strength > 0.3
        except Exception:
            return False
    
    def calculate_growth_rate(self, data: pd.Series, window: int = 4) -> pd.Series:
        """Calculate rolling growth rate.
        
        Args:
            data: Time series data.
            window: Window size for rolling calculation.
            
        Returns:
            Rolling growth rate.
        """
        rolling_mean = data.rolling(window=window).mean()
        growth_rate = rolling_mean.pct_change() * 100
        return growth_rate
    
    def detect_anomalies(self, data: pd.Series, threshold: float = 2.0) -> pd.Series:
        """Detect anomalies in the data.
        
        Args:
            data: Time series data.
            threshold: Z-score threshold for anomaly detection.
            
        Returns:
            Boolean series indicating anomalies.
        """
        z_scores = np.abs((data - data.mean()) / data.std())
        return z_scores > threshold


class MarketTrendForecaster:
    """Main forecaster for market trends."""
    
    def __init__(self) -> None:
        """Initialize market trend forecaster."""
        self.forecasters = {
            'arima': ARIMAForecaster(),
            'exponential_smoothing': ExponentialSmoothingForecaster()
        }
        self.analyzer = TrendAnalyzer()
        
    def forecast_trend(
        self,
        data: pd.Series,
        method: str = 'auto',
        steps: int = 12,
        confidence_level: float = 0.95
    ) -> Dict[str, Any]:
        """Forecast market trend.
        
        Args:
            data: Time series data.
            method: Forecasting method ('auto', 'arima', 'exponential_smoothing').
            steps: Number of steps to forecast.
            confidence_level: Confidence level for intervals.
            
        Returns:
            Dictionary with forecast results.
        """
        # Analyze the data
        trend_type = self.analyzer.detect_trend_type(data)
        has_seasonality = self.analyzer.detect_seasonality(data)
        
        # Select forecasting method
        if method == 'auto':
            if has_seasonality:
                method = 'exponential_smoothing'
            else:
                method = 'arima'
        
        # Fit and predict
        forecaster = self.forecasters[method]
        forecaster.fit(data)
        forecast = forecaster.predict(steps)
        
        # Calculate confidence intervals (simplified)
        std_error = data.std()
        z_score = 1.96 if confidence_level == 0.95 else 2.58
        lower_bound = forecast - z_score * std_error
        upper_bound = forecast + z_score * std_error
        
        return {
            'forecast': forecast,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'method': method,
            'trend_type': trend_type,
            'has_seasonality': has_seasonality,
            'model_info': forecaster.get_model_info()
        }
    
    def evaluate_forecast(
        self,
        actual: pd.Series,
        predicted: pd.Series
    ) -> Dict[str, float]:
        """Evaluate forecast performance.
        
        Args:
            actual: Actual values.
            predicted: Predicted values.
            
        Returns:
            Dictionary with evaluation metrics.
        """
        mae = mean_absolute_error(actual, predicted)
        mse = mean_squared_error(actual, predicted)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((actual - predicted) / actual)) * 100
        
        return {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'mape': mape
        }


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Generate sample data
    from src.data.trend_data import MarketTrendDataGenerator
    
    generator = MarketTrendDataGenerator()
    data = generator.generate_trend_data(periods=52)
    
    # Forecast AI Tools trend
    forecaster = MarketTrendForecaster()
    ai_tools_data = data['AI Tools']
    
    results = forecaster.forecast_trend(ai_tools_data, steps=12)
    print(f"Forecast method: {results['method']}")
    print(f"Trend type: {results['trend_type']}")
    print(f"Has seasonality: {results['has_seasonality']}")

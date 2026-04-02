"""Explainability module for market trend analysis."""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)


class TrendExplainer:
    """Explain market trend analysis models and predictions."""
    
    def __init__(self) -> None:
        """Initialize trend explainer."""
        self.explainer = None
        self.feature_names = None
        self.scaler = StandardScaler()
        
    def create_features(self, data: pd.Series, window: int = 12) -> pd.DataFrame:
        """Create features for trend analysis.
        
        Args:
            data: Time series data.
            window: Window size for feature creation.
            
        Returns:
            DataFrame with engineered features.
        """
        features = pd.DataFrame(index=data.index)
        
        # Lag features
        for lag in range(1, min(window + 1, len(data))):
            features[f'lag_{lag}'] = data.shift(lag)
        
        # Rolling statistics
        for window_size in [3, 6, 12]:
            if len(data) >= window_size:
                features[f'rolling_mean_{window_size}'] = data.rolling(window_size).mean()
                features[f'rolling_std_{window_size}'] = data.rolling(window_size).std()
                features[f'rolling_max_{window_size}'] = data.rolling(window_size).max()
                features[f'rolling_min_{window_size}'] = data.rolling(window_size).min()
        
        # Trend features
        features['trend'] = np.arange(len(data))
        features['trend_squared'] = features['trend'] ** 2
        
        # Seasonal features
        if len(data) >= 12:
            features['month'] = data.index.month if hasattr(data.index, 'month') else np.arange(len(data)) % 12 + 1
            features['quarter'] = features['month'].apply(lambda x: (x - 1) // 3 + 1)
        
        # Change features
        features['pct_change'] = data.pct_change()
        features['diff'] = data.diff()
        
        # Volatility features
        features['volatility'] = data.pct_change().rolling(6).std()
        
        # Remove rows with NaN values
        features = features.dropna()
        
        return features
    
    def fit_explainer(self, X: pd.DataFrame, y: pd.Series, model_type: str = "linear") -> None:
        """Fit explainer model.
        
        Args:
            X: Feature matrix.
            y: Target variable.
            model_type: Type of model to use for explanation.
        """
        self.feature_names = X.columns.tolist()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        if model_type == "linear":
            model = LinearRegression()
        elif model_type == "random_forest":
            model = RandomForestRegressor(n_estimators=100, random_state=42)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        # Fit model
        model.fit(X_scaled, y)
        
        # Create SHAP explainer
        if model_type == "linear":
            self.explainer = shap.LinearExplainer(model, X_scaled)
        else:
            self.explainer = shap.TreeExplainer(model)
        
        logger.info(f"Explainer fitted with {model_type} model")
    
    def explain_prediction(self, X: pd.DataFrame, prediction_idx: int = -1) -> Dict[str, Any]:
        """Explain a specific prediction.
        
        Args:
            X: Feature matrix.
            prediction_idx: Index of prediction to explain.
            
        Returns:
            Dictionary with explanation results.
        """
        if self.explainer is None:
            raise ValueError("Explainer must be fitted before explaining predictions")
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Get SHAP values
        shap_values = self.explainer.shap_values(X_scaled[prediction_idx:prediction_idx+1])
        
        # Create explanation
        explanation = {
            'prediction_idx': prediction_idx,
            'feature_names': self.feature_names,
            'shap_values': shap_values[0].tolist(),
            'feature_values': X.iloc[prediction_idx].tolist(),
            'base_value': self.explainer.expected_value if hasattr(self.explainer, 'expected_value') else 0
        }
        
        # Calculate feature importance
        feature_importance = dict(zip(self.feature_names, np.abs(shap_values[0])))
        explanation['feature_importance'] = dict(sorted(feature_importance.items(), 
                                                      key=lambda x: x[1], reverse=True))
        
        return explanation
    
    def explain_trend(self, data: pd.Series, window: int = 12) -> Dict[str, Any]:
        """Explain overall trend in the data.
        
        Args:
            data: Time series data.
            window: Window size for feature creation.
            
        Returns:
            Dictionary with trend explanation.
        """
        # Create features
        features = self.create_features(data, window)
        
        if len(features) < 10:
            logger.warning("Insufficient data for trend explanation")
            return {'error': 'Insufficient data for trend explanation'}
        
        # Use last 80% for training, last 20% for explanation
        split_idx = int(len(features) * 0.8)
        X_train = features.iloc[:split_idx]
        y_train = data.iloc[:split_idx]
        X_explain = features.iloc[split_idx:]
        
        # Fit explainer
        self.fit_explainer(X_train, y_train, model_type="random_forest")
        
        # Explain recent predictions
        explanations = []
        for i in range(len(X_explain)):
            explanation = self.explain_prediction(X_explain, i)
            explanations.append(explanation)
        
        # Aggregate explanations
        avg_feature_importance = {}
        for explanation in explanations:
            for feature, importance in explanation['feature_importance'].items():
                if feature not in avg_feature_importance:
                    avg_feature_importance[feature] = []
                avg_feature_importance[feature].append(importance)
        
        # Calculate average importance
        for feature in avg_feature_importance:
            avg_feature_importance[feature] = np.mean(avg_feature_importance[feature])
        
        # Sort by importance
        avg_feature_importance = dict(sorted(avg_feature_importance.items(), 
                                           key=lambda x: x[1], reverse=True))
        
        return {
            'trend_explanation': avg_feature_importance,
            'individual_explanations': explanations,
            'data_summary': {
                'length': len(data),
                'mean': data.mean(),
                'std': data.std(),
                'trend_slope': np.polyfit(range(len(data)), data.values, 1)[0]
            }
        }


class UncertaintyQuantifier:
    """Quantify uncertainty in forecasts and predictions."""
    
    def __init__(self) -> None:
        """Initialize uncertainty quantifier."""
        pass
    
    def calculate_prediction_intervals(
        self,
        forecast: pd.Series,
        historical_data: pd.Series,
        confidence_level: float = 0.95
    ) -> Tuple[pd.Series, pd.Series]:
        """Calculate prediction intervals for forecasts.
        
        Args:
            forecast: Forecast values.
            historical_data: Historical data for error estimation.
            confidence_level: Confidence level for intervals.
            
        Returns:
            Tuple of (lower_bound, upper_bound) series.
        """
        # Calculate historical errors
        if len(historical_data) > 1:
            errors = historical_data.diff().dropna()
            error_std = errors.std()
        else:
            error_std = historical_data.std() * 0.1  # Default assumption
        
        # Calculate z-score for confidence level
        if confidence_level == 0.90:
            z_score = 1.645
        elif confidence_level == 0.95:
            z_score = 1.96
        elif confidence_level == 0.99:
            z_score = 2.576
        else:
            z_score = 1.96  # Default to 95%
        
        # Calculate intervals
        margin_of_error = z_score * error_std
        lower_bound = forecast - margin_of_error
        upper_bound = forecast + margin_of_error
        
        return lower_bound, upper_bound
    
    def calculate_model_uncertainty(
        self,
        models: List[Any],
        data: pd.Series,
        steps: int = 12
    ) -> Dict[str, Any]:
        """Calculate uncertainty from multiple models.
        
        Args:
            models: List of fitted models.
            data: Time series data.
            steps: Number of steps to forecast.
            
        Returns:
            Dictionary with uncertainty metrics.
        """
        predictions = []
        
        for model in models:
            try:
                if hasattr(model, 'predict'):
                    pred = model.predict(steps)
                elif hasattr(model, 'forecast'):
                    pred = model.forecast(steps)
                else:
                    continue
                
                predictions.append(pred)
            except Exception as e:
                logger.warning(f"Error getting prediction from model: {e}")
                continue
        
        if not predictions:
            return {'error': 'No valid predictions obtained'}
        
        predictions = np.array(predictions)
        
        # Calculate ensemble statistics
        mean_prediction = np.mean(predictions, axis=0)
        std_prediction = np.std(predictions, axis=0)
        
        # Calculate confidence intervals
        lower_bound = mean_prediction - 1.96 * std_prediction
        upper_bound = mean_prediction + 1.96 * std_prediction
        
        return {
            'mean_prediction': mean_prediction,
            'std_prediction': std_prediction,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'model_agreement': 1 - (std_prediction / (mean_prediction + 1e-8)),
            'prediction_range': np.max(predictions, axis=0) - np.min(predictions, axis=0)
        }
    
    def assess_forecast_reliability(
        self,
        historical_forecasts: pd.Series,
        actual_values: pd.Series
    ) -> Dict[str, float]:
        """Assess reliability of historical forecasts.
        
        Args:
            historical_forecasts: Historical forecast values.
            actual_values: Actual observed values.
            
        Returns:
            Dictionary with reliability metrics.
        """
        if len(historical_forecasts) != len(actual_values):
            min_len = min(len(historical_forecasts), len(actual_values))
            historical_forecasts = historical_forecasts.iloc[:min_len]
            actual_values = actual_values.iloc[:min_len]
        
        # Calculate errors
        errors = actual_values - historical_forecasts
        abs_errors = np.abs(errors)
        
        # Reliability metrics
        mae = abs_errors.mean()
        rmse = np.sqrt((errors ** 2).mean())
        mape = np.mean(abs_errors / (actual_values + 1e-8)) * 100
        
        # Consistency metrics
        error_consistency = 1 - (errors.std() / (abs_errors.mean() + 1e-8))
        
        # Direction accuracy
        if len(errors) > 1:
            actual_direction = np.sign(actual_values.diff().dropna())
            forecast_direction = np.sign(historical_forecasts.diff().dropna())
            direction_accuracy = np.mean(actual_direction == forecast_direction) * 100
        else:
            direction_accuracy = 0
        
        return {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'error_consistency': error_consistency,
            'direction_accuracy': direction_accuracy,
            'reliability_score': max(0, 1 - mape / 100)  # Simple reliability score
        }


class RiskAssessor:
    """Assess risks associated with trend analysis and forecasts."""
    
    def __init__(self) -> None:
        """Initialize risk assessor."""
        pass
    
    def assess_data_quality_risk(self, data: pd.Series) -> Dict[str, Any]:
        """Assess data quality risks.
        
        Args:
            data: Time series data.
            
        Returns:
            Dictionary with data quality risk assessment.
        """
        risks = {}
        
        # Missing data risk
        missing_pct = data.isnull().sum() / len(data) * 100
        risks['missing_data_risk'] = 'high' if missing_pct > 10 else 'medium' if missing_pct > 5 else 'low'
        risks['missing_data_percentage'] = missing_pct
        
        # Outlier risk
        q1, q3 = data.quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers = data[(data < q1 - 1.5 * iqr) | (data > q3 + 1.5 * iqr)]
        outlier_pct = len(outliers) / len(data) * 100
        risks['outlier_risk'] = 'high' if outlier_pct > 10 else 'medium' if outlier_pct > 5 else 'low'
        risks['outlier_percentage'] = outlier_pct
        
        # Volatility risk
        volatility = data.pct_change().std() * 100
        risks['volatility_risk'] = 'high' if volatility > 20 else 'medium' if volatility > 10 else 'low'
        risks['volatility_percentage'] = volatility
        
        # Trend stability risk
        if len(data) > 10:
            # Calculate trend stability using rolling regression
            window = min(10, len(data) // 2)
            slopes = []
            for i in range(len(data) - window):
                y = data.iloc[i:i+window].values
                x = np.arange(len(y))
                slope, _ = np.polyfit(x, y, 1)
                slopes.append(slope)
            
            slope_std = np.std(slopes)
            risks['trend_stability_risk'] = 'high' if slope_std > data.std() else 'medium' if slope_std > data.std() * 0.5 else 'low'
            risks['trend_stability_score'] = slope_std
        else:
            risks['trend_stability_risk'] = 'unknown'
            risks['trend_stability_score'] = np.nan
        
        return risks
    
    def assess_model_risk(self, model_performance: Dict[str, float]) -> Dict[str, Any]:
        """Assess model-related risks.
        
        Args:
            model_performance: Dictionary with model performance metrics.
            
        Returns:
            Dictionary with model risk assessment.
        """
        risks = {}
        
        # Accuracy risk
        mape = model_performance.get('mape', 100)
        risks['accuracy_risk'] = 'high' if mape > 20 else 'medium' if mape > 10 else 'low'
        risks['accuracy_score'] = mape
        
        # Consistency risk
        rmse = model_performance.get('rmse', float('inf'))
        mae = model_performance.get('mae', float('inf'))
        consistency_ratio = rmse / mae if mae > 0 else float('inf')
        risks['consistency_risk'] = 'high' if consistency_ratio > 2 else 'medium' if consistency_ratio > 1.5 else 'low'
        risks['consistency_score'] = consistency_ratio
        
        # Overall model risk
        risk_scores = []
        if risks['accuracy_risk'] == 'high':
            risk_scores.append(3)
        elif risks['accuracy_risk'] == 'medium':
            risk_scores.append(2)
        else:
            risk_scores.append(1)
        
        if risks['consistency_risk'] == 'high':
            risk_scores.append(3)
        elif risks['consistency_risk'] == 'medium':
            risk_scores.append(2)
        else:
            risk_scores.append(1)
        
        avg_risk_score = np.mean(risk_scores)
        risks['overall_model_risk'] = 'high' if avg_risk_score > 2.5 else 'medium' if avg_risk_score > 1.5 else 'low'
        risks['overall_risk_score'] = avg_risk_score
        
        return risks
    
    def assess_business_risk(
        self,
        forecast: pd.Series,
        historical_data: pd.Series,
        business_config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Assess business-related risks.
        
        Args:
            forecast: Forecast values.
            historical_data: Historical data.
            business_config: Business configuration parameters.
            
        Returns:
            Dictionary with business risk assessment.
        """
        risks = {}
        
        # Forecast volatility risk
        forecast_volatility = forecast.pct_change().std() * 100
        risks['forecast_volatility_risk'] = 'high' if forecast_volatility > 15 else 'medium' if forecast_volatility > 8 else 'low'
        risks['forecast_volatility'] = forecast_volatility
        
        # Growth rate risk
        if len(historical_data) > 1:
            historical_growth = (historical_data.iloc[-1] - historical_data.iloc[0]) / historical_data.iloc[0] * 100
            forecast_growth = (forecast.iloc[-1] - forecast.iloc[0]) / forecast.iloc[0] * 100
            
            growth_acceleration = forecast_growth - historical_growth
            risks['growth_acceleration_risk'] = 'high' if abs(growth_acceleration) > 50 else 'medium' if abs(growth_acceleration) > 25 else 'low'
            risks['growth_acceleration'] = growth_acceleration
        
        # Service level risk
        target_service_level = business_config.get('service_levels', {}).get('target', 0.95)
        min_service_level = business_config.get('service_levels', {}).get('minimum', 0.90)
        
        # Estimate service level based on forecast accuracy
        if len(historical_data) > 5:
            recent_errors = np.abs(historical_data.iloc[-5:].pct_change().dropna())
            estimated_accuracy = 1 - recent_errors.mean()
            risks['service_level_risk'] = 'high' if estimated_accuracy < min_service_level else 'medium' if estimated_accuracy < target_service_level else 'low'
            risks['estimated_service_level'] = estimated_accuracy
        
        return risks


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Generate sample data
    from src.data.trend_data import MarketTrendDataGenerator
    
    generator = MarketTrendDataGenerator()
    data = generator.generate_trend_data(periods=52)
    
    # Explain trend
    explainer = TrendExplainer()
    explanation = explainer.explain_trend(data['AI Tools'])
    
    print("Trend Explanation:")
    print(f"Top features: {list(explanation['trend_explanation'].keys())[:5]}")
    
    # Quantify uncertainty
    quantifier = UncertaintyQuantifier()
    forecast = pd.Series([100, 105, 110, 115, 120])
    lower, upper = quantifier.calculate_prediction_intervals(forecast, data['AI Tools'])
    
    print(f"Prediction intervals: {lower.iloc[0]:.2f} - {upper.iloc[0]:.2f}")
    
    # Assess risks
    assessor = RiskAssessor()
    data_risks = assessor.assess_data_quality_risk(data['AI Tools'])
    
    print(f"Data quality risk: {data_risks['missing_data_risk']}")
    print(f"Volatility risk: {data_risks['volatility_risk']}")

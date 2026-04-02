"""Tests for Market Trend Analysis."""

import unittest
import tempfile
import shutil
from pathlib import Path
import pandas as pd
import numpy as np

# Add src to path
import sys
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data.trend_data import MarketTrendDataGenerator, load_trend_data, save_trend_data
from src.forecasting.trend_forecaster import MarketTrendForecaster, ARIMAForecaster, ExponentialSmoothingForecaster
from src.eval.trend_evaluator import TrendEvaluator
from src.utils.config import ConfigManager


class TestDataGeneration(unittest.TestCase):
    """Test data generation functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = MarketTrendDataGenerator(seed=42)
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_generate_trend_data(self):
        """Test trend data generation."""
        data = self.generator.generate_trend_data(periods=12, trends=["AI Tools", "Remote Work"])
        
        self.assertIsInstance(data, pd.DataFrame)
        self.assertEqual(len(data), 12)
        self.assertEqual(len(data.columns), 2)
        self.assertIn("AI Tools", data.columns)
        self.assertIn("Remote Work", data.columns)
        
        # Check that all values are non-negative
        self.assertTrue((data >= 0).all().all())
    
    def test_save_and_load_data(self):
        """Test saving and loading data."""
        data = self.generator.generate_trend_data(periods=12)
        
        # Save data
        file_path = Path(self.temp_dir) / "test_data.csv"
        save_trend_data(data, file_path)
        
        # Load data
        loaded_data = load_trend_data(file_path)
        
        # Check that data is preserved
        pd.testing.assert_frame_equal(data, loaded_data)
    
    def test_trend_patterns(self):
        """Test different trend patterns."""
        data = self.generator.generate_trend_data(
            periods=52,
            trends=["AI Tools", "Remote Work", "Sustainability"]
        )
        
        # Check that different trends have different patterns
        ai_tools = data["AI Tools"]
        remote_work = data["Remote Work"]
        
        # AI Tools should generally be increasing (growth pattern)
        ai_growth = (ai_tools.iloc[-1] - ai_tools.iloc[0]) / ai_tools.iloc[0]
        
        # Remote Work should generally be decreasing (decline pattern)
        remote_growth = (remote_work.iloc[-1] - remote_work.iloc[0]) / remote_work.iloc[0]
        
        self.assertGreater(ai_growth, 0)  # AI Tools should grow
        self.assertLess(remote_growth, 0)  # Remote Work should decline


class TestForecasting(unittest.TestCase):
    """Test forecasting functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = MarketTrendDataGenerator(seed=42)
        self.data = self.generator.generate_trend_data(periods=52)
        self.forecaster = MarketTrendForecaster()
    
    def test_arima_forecaster(self):
        """Test ARIMA forecaster."""
        arima = ARIMAForecaster()
        trend_data = self.data["AI Tools"]
        
        # Fit and predict
        arima.fit(trend_data)
        predictions = arima.predict(12)
        
        self.assertEqual(len(predictions), 12)
        self.assertIsInstance(predictions, pd.Series)
        
        # Check model info
        model_info = arima.get_model_info()
        self.assertEqual(model_info["model"], "ARIMA")
        self.assertTrue(model_info["fitted"])
    
    def test_exponential_smoothing_forecaster(self):
        """Test exponential smoothing forecaster."""
        es = ExponentialSmoothingForecaster()
        trend_data = self.data["AI Tools"]
        
        # Fit and predict
        es.fit(trend_data)
        predictions = es.predict(12)
        
        self.assertEqual(len(predictions), 12)
        self.assertIsInstance(predictions, pd.Series)
        
        # Check model info
        model_info = es.get_model_info()
        self.assertEqual(model_info["model"], "ExponentialSmoothing")
        self.assertTrue(model_info["fitted"])
    
    def test_market_trend_forecaster(self):
        """Test main market trend forecaster."""
        trend_data = self.data["AI Tools"]
        
        # Test auto method selection
        results = self.forecaster.forecast_trend(trend_data, method="auto", steps=12)
        
        self.assertIn("forecast", results)
        self.assertIn("method", results)
        self.assertIn("trend_type", results)
        self.assertEqual(len(results["forecast"]), 12)
        
        # Test specific method
        results_arima = self.forecaster.forecast_trend(trend_data, method="arima", steps=12)
        self.assertEqual(results_arima["method"], "arima")


class TestEvaluation(unittest.TestCase):
    """Test evaluation functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = MarketTrendDataGenerator(seed=42)
        self.data = self.generator.generate_trend_data(periods=52)
        self.evaluator = TrendEvaluator()
    
    def test_forecast_metrics(self):
        """Test forecast metrics calculation."""
        actual = pd.Series([100, 110, 120, 130, 140])
        predicted = pd.Series([105, 115, 125, 135, 145])
        
        metrics = self.evaluator.calculate_forecast_metrics(actual, predicted, "test_method")
        
        self.assertIn("mae", metrics)
        self.assertIn("rmse", metrics)
        self.assertIn("mape", metrics)
        self.assertIn("r2", metrics)
        self.assertEqual(metrics["method"], "test_method")
        
        # MAE should be 5 (all predictions are 5 units higher)
        self.assertAlmostEqual(metrics["mae"], 5.0, places=2)
    
    def test_trend_analysis_metrics(self):
        """Test trend analysis metrics calculation."""
        metrics = self.evaluator.calculate_trend_analysis_metrics(self.data)
        
        self.assertIsInstance(metrics, dict)
        
        for trend_name in self.data.columns:
            self.assertIn(trend_name, metrics)
            trend_metrics = metrics[trend_name]
            
            self.assertIn("total_growth_pct", trend_metrics)
            self.assertIn("volatility_pct", trend_metrics)
            self.assertIn("trend_strength", trend_metrics)
            self.assertIn("current_value", trend_metrics)
    
    def test_leaderboard_creation(self):
        """Test leaderboard creation."""
        results = [
            {"method": "method1", "mae": 10.0, "rmse": 12.0},
            {"method": "method2", "mae": 8.0, "rmse": 10.0},
            {"method": "method3", "mae": 15.0, "rmse": 18.0}
        ]
        
        leaderboard = self.evaluator.create_leaderboard(results, metric="mae")
        
        self.assertIsInstance(leaderboard, pd.DataFrame)
        self.assertEqual(len(leaderboard), 3)
        self.assertIn("rank", leaderboard.columns)
        self.assertIn("method", leaderboard.columns)
        
        # Check that methods are ranked by MAE (ascending)
        self.assertEqual(leaderboard.iloc[0]["method"], "method2")  # Best MAE
        self.assertEqual(leaderboard.iloc[0]["rank"], 1)


class TestConfiguration(unittest.TestCase):
    """Test configuration management."""
    
    def test_config_manager(self):
        """Test configuration manager."""
        config_manager = ConfigManager()
        
        # Test getting configuration values
        data_config = config_manager.get_data_config()
        self.assertIsInstance(data_config, dict)
        
        # Test getting specific values
        seed = config_manager.get("data.seed")
        self.assertIsInstance(seed, int)
        
        # Test setting values
        config_manager.set("test.value", 42)
        test_value = config_manager.get("test.value")
        self.assertEqual(test_value, 42)


class TestIntegration(unittest.TestCase):
    """Test integration between components."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = MarketTrendDataGenerator(seed=42)
        self.data = self.generator.generate_trend_data(periods=52)
    
    def test_end_to_end_pipeline(self):
        """Test complete end-to-end pipeline."""
        from src.eval.trend_evaluator import evaluate_trend_analysis_pipeline
        
        # Create forecasters
        forecaster = MarketTrendForecaster()
        forecasters = {
            'arima': forecaster.forecasters['arima'],
            'exponential_smoothing': forecaster.forecasters['exponential_smoothing']
        }
        
        # Run evaluation pipeline
        results = evaluate_trend_analysis_pipeline(self.data, forecasters, test_size=12)
        
        # Check results structure
        self.assertIn("trend_metrics", results)
        self.assertIn("forecast_results", results)
        self.assertIn("leaderboard", results)
        self.assertIn("best_model", results)
        
        # Check that we have results for each trend
        for trend_name in self.data.columns:
            self.assertIn(trend_name, results["forecast_results"])
        
        # Check leaderboard
        leaderboard = results["leaderboard"]
        self.assertIsInstance(leaderboard, pd.DataFrame)
        self.assertGreater(len(leaderboard), 0)


if __name__ == "__main__":
    # Run tests
    unittest.main(verbosity=2)

"""Data handling module for market trend analysis."""

import logging
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from pandera import Column, DataFrameSchema, Field, check_input, check_output

logger = logging.getLogger(__name__)

# Set random seeds for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


class MarketTrendDataGenerator:
    """Generate synthetic market trend data for analysis and testing.
    
    This class creates realistic market trend datasets with various patterns
    including seasonal trends, growth/decline cycles, and noise.
    """
    
    def __init__(self, seed: int = RANDOM_SEED) -> None:
        """Initialize the data generator.
        
        Args:
            seed: Random seed for reproducibility.
        """
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)
        
    def generate_trend_data(
        self,
        start_date: str = "2024-01-01",
        periods: int = 52,
        freq: str = "W",
        trends: Optional[List[str]] = None,
        noise_level: float = 0.1,
    ) -> pd.DataFrame:
        """Generate synthetic market trend data.
        
        Args:
            start_date: Start date for the time series.
            periods: Number of periods to generate.
            freq: Frequency of the time series ('W' for weekly, 'D' for daily).
            trends: List of trend names to generate. If None, uses default trends.
            noise_level: Level of noise to add (0.0 to 1.0).
            
        Returns:
            DataFrame with time series data for each trend.
        """
        if trends is None:
            trends = [
                "AI Tools",
                "Remote Work", 
                "Sustainability",
                "E-commerce",
                "Cryptocurrency",
                "Electric Vehicles",
                "Cloud Computing",
                "Cybersecurity"
            ]
            
        # Create date range
        date_range = pd.date_range(start=start_date, periods=periods, freq=freq)
        
        # Generate trend data
        trend_data = {}
        
        for trend in trends:
            # Generate base trend with different patterns
            base_values = self._generate_trend_pattern(
                periods=periods,
                trend_type=self._get_trend_type(trend),
                noise_level=noise_level
            )
            trend_data[trend] = base_values
            
        df = pd.DataFrame(trend_data, index=date_range)
        
        # Validate schema
        df = self._validate_trend_data(df)
        
        logger.info(f"Generated trend data for {len(trends)} trends over {periods} periods")
        return df
    
    def _generate_trend_pattern(
        self,
        periods: int,
        trend_type: str,
        noise_level: float,
    ) -> np.ndarray:
        """Generate a specific trend pattern.
        
        Args:
            periods: Number of periods.
            trend_type: Type of trend ('growth', 'decline', 'seasonal', 'cyclical').
            noise_level: Level of noise to add.
            
        Returns:
            Array of trend values.
        """
        t = np.arange(periods)
        
        if trend_type == "growth":
            # Exponential growth with some saturation
            base = 100 * (1 + 0.05 * t) * np.exp(-0.001 * t)
        elif trend_type == "decline":
            # Gradual decline
            base = 300 * np.exp(-0.02 * t)
        elif trend_type == "seasonal":
            # Seasonal pattern with growth
            seasonal = 50 * np.sin(2 * np.pi * t / 26)  # 26-week cycle
            trend = 0.5 * t
            base = 150 + seasonal + trend
        elif trend_type == "cyclical":
            # Cyclical pattern
            cycle1 = 30 * np.sin(2 * np.pi * t / 13)  # 13-week cycle
            cycle2 = 20 * np.sin(2 * np.pi * t / 39)   # 39-week cycle
            base = 200 + cycle1 + cycle2
        else:
            # Random walk
            base = 200 + np.cumsum(np.random.normal(0, 5, periods))
            
        # Add noise
        noise = np.random.normal(0, noise_level * np.std(base), periods)
        values = base + noise
        
        # Ensure non-negative values
        values = np.maximum(values, 0)
        
        return values
    
    def _get_trend_type(self, trend_name: str) -> str:
        """Get trend type based on trend name.
        
        Args:
            trend_name: Name of the trend.
            
        Returns:
            Trend type string.
        """
        trend_mapping = {
            "AI Tools": "growth",
            "Remote Work": "decline", 
            "Sustainability": "growth",
            "E-commerce": "seasonal",
            "Cryptocurrency": "cyclical",
            "Electric Vehicles": "growth",
            "Cloud Computing": "growth",
            "Cybersecurity": "seasonal",
        }
        return trend_mapping.get(trend_name, "cyclical")
    
    @check_input(DataFrameSchema({
        "AI Tools": Column(float, Field(ge=0)),
        "Remote Work": Column(float, Field(ge=0)),
        "Sustainability": Column(float, Field(ge=0)),
    }, strict=False))
    @check_output(DataFrameSchema({
        "AI Tools": Column(float, Field(ge=0)),
        "Remote Work": Column(float, Field(ge=0)),
        "Sustainability": Column(float, Field(ge=0)),
    }, strict=False))
    def _validate_trend_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate trend data schema.
        
        Args:
            df: DataFrame to validate.
            
        Returns:
            Validated DataFrame.
        """
        # Ensure all values are non-negative
        df = df.clip(lower=0)
        
        # Ensure numeric types
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
        return df


def load_trend_data(file_path: Union[str, Path]) -> pd.DataFrame:
    """Load trend data from file.
    
    Args:
        file_path: Path to the data file.
        
    Returns:
        Loaded DataFrame.
    """
    file_path = Path(file_path)
    
    if file_path.suffix == '.csv':
        df = pd.read_csv(file_path, index_col=0, parse_dates=True)
    elif file_path.suffix == '.parquet':
        df = pd.read_parquet(file_path)
    elif file_path.suffix == '.json':
        df = pd.read_json(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    logger.info(f"Loaded trend data from {file_path}")
    return df


def save_trend_data(df: pd.DataFrame, file_path: Union[str, Path]) -> None:
    """Save trend data to file.
    
    Args:
        df: DataFrame to save.
        file_path: Path to save the data.
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    if file_path.suffix == '.csv':
        df.to_csv(file_path)
    elif file_path.suffix == '.parquet':
        df.to_parquet(file_path)
    elif file_path.suffix == '.json':
        df.to_json(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    logger.info(f"Saved trend data to {file_path}")


def create_sample_dataset(output_dir: Union[str, Path] = "data/raw") -> None:
    """Create a sample dataset for demonstration.
    
    Args:
        output_dir: Directory to save the sample data.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    generator = MarketTrendDataGenerator()
    
    # Generate weekly data for 2 years
    weekly_data = generator.generate_trend_data(
        start_date="2022-01-01",
        periods=104,  # 2 years of weekly data
        freq="W"
    )
    
    # Generate daily data for 6 months
    daily_data = generator.generate_trend_data(
        start_date="2024-01-01",
        periods=180,  # 6 months of daily data
        freq="D"
    )
    
    # Save datasets
    save_trend_data(weekly_data, output_dir / "market_trends_weekly.csv")
    save_trend_data(daily_data, output_dir / "market_trends_daily.csv")
    
    logger.info(f"Sample datasets created in {output_dir}")


if __name__ == "__main__":
    # Create sample dataset when run directly
    logging.basicConfig(level=logging.INFO)
    create_sample_dataset()

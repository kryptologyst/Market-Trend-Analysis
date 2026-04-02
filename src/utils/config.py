"""Configuration management for Market Trend Analysis."""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


class ConfigManager:
    """Manage configuration for the Market Trend Analysis project."""
    
    def __init__(self, config_path: Optional[Union[str, Path]] = None) -> None:
        """Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file. If None, uses default config.
        """
        if config_path is None:
            config_path = Path(__file__).parent.parent / "configs" / "config.yaml"
        
        self.config_path = Path(config_path)
        self.config = self._load_config()
        
    def _load_config(self) -> OmegaConf:
        """Load configuration from file.
        
        Returns:
            OmegaConf configuration object.
        """
        try:
            config = OmegaConf.load(self.config_path)
            logger.info(f"Configuration loaded from {self.config_path}")
            return config
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            # Return default configuration
            return self._get_default_config()
    
    def _get_default_config(self) -> OmegaConf:
        """Get default configuration.
        
        Returns:
            Default OmegaConf configuration.
        """
        default_config = {
            "data": {
                "seed": 42,
                "trends": ["AI Tools", "Remote Work", "Sustainability"],
                "synthetic": {
                    "start_date": "2024-01-01",
                    "periods": 52,
                    "freq": "W",
                    "noise_level": 0.1
                },
                "paths": {
                    "raw": "data/raw",
                    "processed": "data/processed",
                    "external": "data/external"
                }
            },
            "model": {
                "forecasting": {
                    "methods": ["arima", "exponential_smoothing"],
                    "arima": {"order": [1, 1, 1]},
                    "exponential_smoothing": {"trend": "add", "seasonal": None}
                },
                "evaluation": {
                    "test_size": 12,
                    "cv_splits": 5,
                    "metrics": ["mae", "rmse", "mape", "r2"]
                }
            },
            "visualization": {
                "matplotlib": {"figsize": [12, 8], "style": "seaborn-v0_8"},
                "plotly": {"template": "plotly_white", "width": 1000, "height": 600}
            },
            "business": {
                "costs": {"cost_per_unit": 1.0, "revenue_per_unit": 2.0},
                "service_levels": {"target": 0.95, "minimum": 0.90}
            },
            "logging": {
                "level": "INFO",
                "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            },
            "output": {
                "paths": {
                    "plots": "assets/plots",
                    "models": "assets/models",
                    "data": "assets/data"
                }
            }
        }
        
        return OmegaConf.create(default_config)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation).
            default: Default value if key not found.
            
        Returns:
            Configuration value.
        """
        try:
            return OmegaConf.select(self.config, key, default=default)
        except Exception as e:
            logger.warning(f"Error getting config key '{key}': {e}")
            return default
    
    def set(self, key: str, value: Any) -> None:
        """Set configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation).
            value: Value to set.
        """
        try:
            OmegaConf.set(self.config, key, value)
            logger.info(f"Configuration key '{key}' set to {value}")
        except Exception as e:
            logger.error(f"Error setting config key '{key}': {e}")
    
    def save(self, path: Optional[Union[str, Path]] = None) -> None:
        """Save configuration to file.
        
        Args:
            path: Path to save configuration. If None, uses original path.
        """
        save_path = Path(path) if path else self.config_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(save_path, 'w') as f:
                yaml.dump(OmegaConf.to_yaml(self.config), f, default_flow_style=False)
            logger.info(f"Configuration saved to {save_path}")
        except Exception as e:
            logger.error(f"Error saving configuration: {e}")
    
    def get_data_config(self) -> Dict[str, Any]:
        """Get data configuration.
        
        Returns:
            Data configuration dictionary.
        """
        return self.get("data", {})
    
    def get_model_config(self) -> Dict[str, Any]:
        """Get model configuration.
        
        Returns:
            Model configuration dictionary.
        """
        return self.get("model", {})
    
    def get_visualization_config(self) -> Dict[str, Any]:
        """Get visualization configuration.
        
        Returns:
            Visualization configuration dictionary.
        """
        return self.get("visualization", {})
    
    def get_business_config(self) -> Dict[str, Any]:
        """Get business configuration.
        
        Returns:
            Business configuration dictionary.
        """
        return self.get("business", {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration.
        
        Returns:
            Logging configuration dictionary.
        """
        return self.get("logging", {})
    
    def get_output_config(self) -> Dict[str, Any]:
        """Get output configuration.
        
        Returns:
            Output configuration dictionary.
        """
        return self.get("output", {})


# Global configuration instance
config = ConfigManager()


def get_config() -> ConfigManager:
    """Get global configuration instance.
    
    Returns:
        Global configuration manager.
    """
    return config


def setup_logging(config_manager: Optional[ConfigManager] = None) -> None:
    """Setup logging based on configuration.
    
    Args:
        config_manager: Configuration manager. If None, uses global config.
    """
    if config_manager is None:
        config_manager = config
    
    logging_config = config_manager.get_logging_config()
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, logging_config.get("level", "INFO")),
        format=logging_config.get("format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    
    # Create log directory if specified
    log_file = logging_config.get("file")
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Add file handler
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(logging.Formatter(logging_config.get("format")))
        logging.getLogger().addHandler(file_handler)
    
    logger.info("Logging configured successfully")


if __name__ == "__main__":
    # Example usage
    config_manager = ConfigManager()
    
    # Get specific configurations
    data_config = config_manager.get_data_config()
    model_config = config_manager.get_model_config()
    
    print("Data Configuration:")
    print(f"  Seed: {data_config.get('seed')}")
    print(f"  Trends: {data_config.get('trends')}")
    
    print("\nModel Configuration:")
    print(f"  Forecasting methods: {model_config.get('forecasting', {}).get('methods')}")
    print(f"  Test size: {model_config.get('evaluation', {}).get('test_size')}")
    
    # Setup logging
    setup_logging(config_manager)

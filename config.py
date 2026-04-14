"""
config.py
---------
Centralized configuration management for the Multi-Flavor Model Logging System.
Loads environment variables from .env file and provides sensible defaults.
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    # dotenv is optional
    def load_dotenv(*args, **kwargs):
        pass


# Load .env file if it exists
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(env_path)


class Config:
    """Base configuration class."""
    
    # ============================================================
    # Flask Configuration
    # ============================================================
    FLASK_ENV = os.getenv("FLASK_ENV", "development")
    FLASK_DEBUG = os.getenv("FLASK_DEBUG", "False").lower() in ("true", "1", "yes")
    FLASK_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
    FLASK_PORT = int(os.getenv("FLASK_PORT", 5000))
    
    # ============================================================
    # MLflow Configuration
    # ============================================================
    MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "multi_flavor_experiment")
    MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    
    # ============================================================
    # Model & Data Configuration
    # ============================================================
    RANDOM_STATE = int(os.getenv("RANDOM_STATE", 42))
    TRAIN_TEST_SPLIT = float(os.getenv("TRAIN_TEST_SPLIT", 0.2))
    STANDARDIZE_FEATURES = os.getenv("STANDARDIZE_FEATURES", "true").lower() in ("true", "1", "yes")
    
    # ============================================================
    # PyTorch Configuration
    # ============================================================
    USE_GPU = os.getenv("USE_GPU", "true").lower() in ("true", "1", "yes")
    TORCH_DEVICE = os.getenv("TORCH_DEVICE", "auto")
    
    # ============================================================
    # Logging & Debug
    # ============================================================
    VERBOSE_LOGGING = os.getenv("VERBOSE_LOGGING", "false").lower() in ("true", "1", "yes")
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    
    # ============================================================
    # Computed Properties
    # ============================================================
    PROJECT_ROOT = Path(__file__).parent
    TEMPLATES_DIR = PROJECT_ROOT / "templates"
    STATIC_DIR = PROJECT_ROOT / "static"
    MLRUNS_DIR = PROJECT_ROOT / "mlruns"
    
    @classmethod
    def get_torch_device(cls):
        """Get PyTorch device based on configuration.
        
        Returns:
            str: 'cuda' if available and USE_GPU is True, else 'cpu'
        """
        if cls.TORCH_DEVICE == "auto":
            try:
                import torch
                if cls.USE_GPU and torch.cuda.is_available():
                    return "cuda"
            except ImportError:
                pass
            return "cpu"
        return cls.TORCH_DEVICE
    
    @classmethod
    def log_config(cls):
        """Log current configuration (for debugging)."""
        import logging
        logger = logging.getLogger(__name__)
        logger.info("=== Configuration Loaded ===")
        logger.info(f"Flask Environment: {cls.FLASK_ENV}")
        logger.info(f"Flask Debug: {cls.FLASK_DEBUG}")
        logger.info(f"Flask Port: {cls.FLASK_PORT}")
        logger.info(f"MLflow Experiment: {cls.MLFLOW_EXPERIMENT_NAME}")
        logger.info(f"Random State: {cls.RANDOM_STATE}")
        logger.info(f"Train/Test Split: {cls.TRAIN_TEST_SPLIT}")
        logger.info(f"Use GPU: {cls.USE_GPU}")
        logger.info(f"PyTorch Device: {cls.get_torch_device()}")


# Default configuration instance
config = Config()

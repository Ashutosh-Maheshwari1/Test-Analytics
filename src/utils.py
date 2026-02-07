"""
Utility functions for the ML pipeline
"""
import logging
import yaml
import os
from pathlib import Path

def load_config(config_path: str = "config/config.yaml") -> dict:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def setup_logging(log_level: str = "INFO"):
    """
    Setup logging configuration
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
    """
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def ensure_directories_exist(config: dict):
    """
    Ensure all required directories exist
    
    Args:
        config: Configuration dictionary
    """
    dirs_to_create = [
        config['data']['raw_path'],
        config['data']['processed_path'],
        "models",
        "artifacts"
    ]
    
    for directory in dirs_to_create:
        Path(directory).parent.mkdir(parents=True, exist_ok=True)

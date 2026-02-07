import sys
from pathlib import Path

# Ensure repo root is on path for imports
repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from src.utils import load_config


def test_load_config_contains_data_section():
    config = load_config("config/config.yaml")
    assert isinstance(config, dict)
    assert "data" in config
    assert "preprocessing" in config

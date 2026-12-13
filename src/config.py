"""
YAML config loader utility for rag-playground.

Provides:
- load_yaml_config(path): parses YAML file and returns a dict.
- save_yaml_config(config, path): dumps a dict to a YAML file.

Usage:
    from src.config import load_yaml_config, save_yaml_config
    config = load_yaml_config('config.yaml')
    save_yaml_config(config, 'output_config.yaml')

This utility is used for experiment configuration, model selection, and pipeline parameters.
"""
import yaml
from typing import Any, Dict

def load_yaml_config(path: str) -> Dict[str, Any]:
    """
    Load a YAML config file and return as a dict.
    Args:
        path (str): Path to YAML file.
    Returns:
        dict: Parsed config dictionary.
    """
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def save_yaml_config(config: Dict[str, Any], path: str) -> None:
    """
    Save a dictionary as a YAML config file.
    Args:
        config (dict): Config dictionary to write.
        path (str): Path to YAML file.
    """
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(config, f, default_flow_style=False, sort_keys=False)

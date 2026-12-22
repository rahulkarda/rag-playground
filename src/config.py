"""
YAML config loader utility for rag-playground.

Provides:
- load_yaml_config(path): parses YAML file and returns a dict.
- save_yaml_config(config, path): dumps a dict to a YAML file.
- merge_configs(base, override): recursively merges override dict into base dict.
- flatten_config(config, sep): flattens a nested config dictionary with dot notation.
- unflatten_config(flat_config, sep): converts a flattened config dict back to nested structure.

Usage:
    from src.config import load_yaml_config, save_yaml_config, merge_configs, flatten_config, unflatten_config
    config = load_yaml_config('config.yaml')
    save_yaml_config(config, 'output_config.yaml')
    flat_cfg = flatten_config(config)
    nested_cfg = unflatten_config(flat_cfg)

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
        data = yaml.safe_load(f)
        return data if isinstance(data, dict) else {}


def save_yaml_config(config: Dict[str, Any], path: str) -> None:
    """
    Save a dictionary as a YAML config file.
    Args:
        config (dict): Config dictionary to write.
        path (str): Path to YAML file.
    """
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(config, f, default_flow_style=False, sort_keys=False)


def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge an overriding dict into a base dict.
    Args:
        base (dict): Base configuration dictionary.
        override (dict): Overriding configuration dictionary.
    Returns:
        dict: Merged configuration dictionary.
    """
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = merge_configs(result[k], v)
        else:
            result[k] = v
    return result


def flatten_config(config: Dict[str, Any], parent_key: str = '', sep: str = '.') -> Dict[str, Any]:
    """
    Flatten a nested configuration dictionary using prefix keys.
    Args:
        config (dict): Nested configuration dictionary.
        parent_key (str): Prefix for keys at current level.
        sep (str): Separator between nested key levels.
    Returns:
        dict: Flattened dictionary with dot-separated key paths.
    Example:
        >>> flatten_config({'retriever': {'k': 5}})
        {'retriever.k': 5}
    """
    items = []
    for k, v in config.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
        if isinstance(v, dict):
            items.extend(flatten_config(v, parent_key=new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def unflatten_config(flat_config: Dict[str, Any], sep: str = '.') -> Dict[str, Any]:
    """
    Unflatten a dot-separated configuration dictionary back into a nested dict.
    Args:
        flat_config (dict): Flattened dictionary with dot-separated key paths.
        sep (str): Separator between nested key levels.
    Returns:
        dict: Nested configuration dictionary.
    Example:
        >>> unflatten_config({'retriever.k': 5})
        {'retriever': {'k': 5}}
    """
    result: Dict[str, Any] = {}
    for key, value in flat_config.items():
        parts = key.split(sep)
        d = result
        for part in parts[:-1]:
            if part not in d or not isinstance(d[part], dict):
                d[part] = {}
            d = d[part]
        d[parts[-1]] = value
    return result

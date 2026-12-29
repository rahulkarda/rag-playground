"""
YAML config loader utility for rag-playground.

Provides:
- DEFAULT_CONFIG: baseline hyperparameter dictionary for pipeline components.
- get_default_config(): returns a deep copy of DEFAULT_CONFIG.
- load_config(path, overrides): loads config with defaults and optional overrides.
- load_yaml_config(path): parses YAML file and returns a dict.
- save_yaml_config(config, path): dumps a dict to a YAML file.
- merge_configs(base, override): recursively merges override dict into base dict.
- flatten_config(config, sep): flattens a nested config dictionary with dot notation.
- unflatten_config(flat_config, sep): converts a flattened config dict back to nested structure.

Usage:
    from src.config import load_config, get_default_config
    config = load_config('config.yaml', overrides={'retriever': {'top_k': 10}})
"""
import copy
from typing import Any, Dict, Optional
import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "chunker": {
        "chunk_size": 512,
        "chunk_overlap": 128,
        "strategy": "fixed",
    },
    "embedder": {
        "model_name": "all-MiniLM-L6-v2",
        "batch_size": 32,
        "normalize": True,
    },
    "retriever": {
        "strategy": "hybrid",
        "top_k": 5,
        "rrf_k": 60,
    },
    "reranker": {
        "enabled": False,
        "top_k": 3,
        "min_score": 0.0,
    },
    "generator": {
        "model": "gpt-3.5-turbo",
        "temperature": 0.0,
        "max_tokens": 512,
    },
}


def get_default_config() -> Dict[str, Any]:
    """
    Return a deep copy of the default pipeline configuration.
    """
    return copy.deepcopy(DEFAULT_CONFIG)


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


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Load pipeline configuration with defaults as baseline.
    Optionally merges file configuration and in-memory overrides.
    Args:
        path: Optional path to YAML configuration file.
        overrides: Optional nested dict of overrides.
    Returns:
        dict: Merged configuration dictionary.
    """
    config = get_default_config()
    if path:
        file_config = load_yaml_config(path)
        config = merge_configs(config, file_config)
    if overrides:
        config = merge_configs(config, overrides)
    return config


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
    if not isinstance(config, dict):
        return {}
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
    if not isinstance(flat_config, dict):
        return {}
    result: Dict[str, Any] = {}
    for key, value in flat_config.items():
        parts = str(key).split(sep)
        d = result
        for part in parts[:-1]:
            if part not in d or not isinstance(d[part], dict):
                d[part] = {}
            d = d[part]
        d[parts[-1]] = value
    return result

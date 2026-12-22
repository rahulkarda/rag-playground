import pytest
from src.config import (
    load_yaml_config,
    save_yaml_config,
    merge_configs,
    flatten_config,
    unflatten_config,
)


def test_merge_configs_flat():
    base = {"a": 1, "b": 2}
    override = {"b": 3, "c": 4}
    merged = merge_configs(base, override)
    assert merged == {"a": 1, "b": 3, "c": 4}
    # Ensure original dictionary is not mutated
    assert base == {"a": 1, "b": 2}


def test_merge_configs_nested():
    base = {"retriever": {"k": 5, "type": "dense"}, "chunker": {"size": 512}}
    override = {"retriever": {"k": 10}, "embedder": {"model": "all-MiniLM-L6-v2"}}
    merged = merge_configs(base, override)
    assert merged == {
        "retriever": {"k": 10, "type": "dense"},
        "chunker": {"size": 512},
        "embedder": {"model": "all-MiniLM-L6-v2"},
    }


def test_save_and_load_yaml_config(tmp_path):
    config_path = tmp_path / "config.yaml"
    data = {
        "model": "all-MiniLM-L6-v2",
        "chunking": {"size": 512, "overlap": 128},
        "eval": {"enabled": True},
    }
    save_yaml_config(data, str(config_path))
    loaded = load_yaml_config(str(config_path))
    assert loaded == data


def test_flatten_and_unflatten_config():
    nested = {
        "retriever": {"k": 5, "type": "dense"},
        "chunker": {"size": 512},
    }
    flat = flatten_config(nested)
    assert flat == {
        "retriever.k": 5,
        "retriever.type": "dense",
        "chunker.size": 512,
    }
    unflattened = unflatten_config(flat)
    assert unflattened == nested

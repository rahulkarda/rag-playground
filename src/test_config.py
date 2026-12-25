import pytest
from src.config import (
    DEFAULT_CONFIG,
    get_default_config,
    load_config,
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


def test_get_default_config():
    cfg1 = get_default_config()
    cfg2 = get_default_config()
    assert cfg1 == cfg2
    cfg1["chunker"]["chunk_size"] = 1024
    assert cfg2["chunker"]["chunk_size"] == 512


def test_load_config_defaults_and_overrides(tmp_path):
    # default fallback
    cfg = load_config()
    assert cfg["chunker"]["chunk_size"] == 512
    assert cfg["retriever"]["top_k"] == 5

    # in-memory override
    cfg = load_config(overrides={"chunker": {"chunk_size": 256}})
    assert cfg["chunker"]["chunk_size"] == 256
    assert cfg["chunker"]["chunk_overlap"] == 128

    # file config + override
    config_path = tmp_path / "custom.yaml"
    save_yaml_config({"retriever": {"top_k": 10}, "chunker": {"chunk_size": 1024}}, str(config_path))
    cfg = load_config(str(config_path), overrides={"chunker": {"chunk_overlap": 64}})
    assert cfg["retriever"]["top_k"] == 10
    assert cfg["chunker"]["chunk_size"] == 1024
    assert cfg["chunker"]["chunk_overlap"] == 64

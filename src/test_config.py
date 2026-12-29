"""
Unit tests for src/config.py configuration management module.
"""
import os
import tempfile
import unittest

from src.config import (
    DEFAULT_CONFIG,
    get_default_config,
    load_yaml_config,
    save_yaml_config,
    merge_configs,
    load_config,
    flatten_config,
    unflatten_config,
)


class TestConfig(unittest.TestCase):

    def test_get_default_config(self):
        config = get_default_config()
        self.assertEqual(config, DEFAULT_CONFIG)
        config["chunker"]["chunk_size"] = 9999
        self.assertNotEqual(DEFAULT_CONFIG["chunker"]["chunk_size"], 9999)

    def test_merge_configs(self):
        base = {"a": 1, "b": {"c": 2, "d": 3}}
        override = {"b": {"d": 4, "e": 5}, "f": 6}
        merged = merge_configs(base, override)
        expected = {"a": 1, "b": {"c": 2, "d": 4, "e": 5}, "f": 6}
        self.assertEqual(merged, expected)

    def test_save_and_load_yaml_config(self):
        data = {"test_key": "test_value", "nested": {"num": 42}}
        with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
            temp_path = f.name
        try:
            save_yaml_config(data, temp_path)
            loaded = load_yaml_config(temp_path)
            self.assertEqual(loaded, data)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_load_config_with_overrides(self):
        overrides = {"chunker": {"chunk_size": 256}}
        config = load_config(overrides=overrides)
        self.assertEqual(config["chunker"]["chunk_size"], 256)
        self.assertEqual(config["chunker"]["strategy"], DEFAULT_CONFIG["chunker"]["strategy"])

    def test_flatten_config(self):
        nested = {"a": {"b": {"c": 1}}, "d": 2}
        flat = flatten_config(nested)
        self.assertEqual(flat, {"a.b.c": 1, "d": 2})

    def test_flatten_config_non_dict(self):
        self.assertEqual(flatten_config(None), {})
        self.assertEqual(flatten_config("string"), {})

    def test_unflatten_config(self):
        flat = {"a.b.c": 1, "d": 2}
        nested = unflatten_config(flat)
        self.assertEqual(nested, {"a": {"b": {"c": 1}}, "d": 2})

    def test_unflatten_config_non_dict(self):
        self.assertEqual(unflatten_config(None), {})
        self.assertEqual(unflatten_config([1, 2, 3]), {})

    def test_flatten_unflatten_roundtrip(self):
        original = get_default_config()
        flat = flatten_config(original)
        reconstructed = unflatten_config(flat)
        self.assertEqual(reconstructed, original)


if __name__ == "__main__":
    unittest.main()

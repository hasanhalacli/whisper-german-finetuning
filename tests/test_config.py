"""Tests for configuration utilities."""
import pytest
from pathlib import Path
import yaml

from src.utils.config import load_config, get_env_var


class TestLoadConfig:
    """Tests for load_config function."""

    def test_load_yaml_config(self, temp_dir: Path):
        """Test loading a YAML config file."""
        config_path = temp_dir / "config.yaml"
        config_data = {
            "model": {"name": "whisper-small"},
            "training": {"batch_size": 8},
        }
        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        loaded = load_config(str(config_path))
        assert loaded["model"]["name"] == "whisper-small"
        assert loaded["training"]["batch_size"] == 8

    def test_load_nonexistent_config(self):
        """Test loading a non-existent config returns empty dict."""
        result = load_config("/nonexistent/path.yaml")
        assert result == {}


class TestGetEnvVar:
    """Tests for get_env_var function."""

    def test_get_with_default(self, monkeypatch):
        """Test getting env var with default value."""
        monkeypatch.delenv("TEST_VAR", raising=False)
        result = get_env_var("TEST_VAR", default="default_value")
        assert result == "default_value"

    def test_get_existing_var(self, monkeypatch):
        """Test getting existing env var."""
        monkeypatch.setenv("TEST_VAR", "actual_value")
        result = get_env_var("TEST_VAR", default="default")
        assert result == "actual_value"

    def test_type_conversion_int(self, monkeypatch):
        """Test type conversion to int."""
        monkeypatch.setenv("TEST_INT", "42")
        result = get_env_var("TEST_INT", default=0, var_type=int)
        assert result == 42
        assert isinstance(result, int)

    def test_type_conversion_bool(self, monkeypatch):
        """Test type conversion to bool."""
        monkeypatch.setenv("TEST_BOOL", "true")
        result = get_env_var("TEST_BOOL", default=False, var_type=bool)
        assert result is True

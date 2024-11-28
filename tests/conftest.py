"""Pytest configuration and fixtures."""
import pytest
import tempfile
from pathlib import Path


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_config():
    """Sample configuration for testing."""
    return {
        "model": {
            "name": "openai/whisper-tiny",
            "max_audio_length": 30,
            "sample_rate": 16000,
        },
        "training": {
            "batch_size": 2,
            "learning_rate": 1e-4,
            "epochs": 1,
        },
        "lora": {
            "enabled": True,
            "r": 8,
            "alpha": 16,
            "dropout": 0.05,
        },
    }

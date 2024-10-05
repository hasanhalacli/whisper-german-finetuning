"""Configuration utilities."""

import os
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
import yaml


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file and environment variables.

    Environment variables take precedence over config file values.

    Args:
        config_path: Path to YAML config file

    Returns:
        Configuration dictionary
    """
    # Load .env file
    load_dotenv()

    config = {}

    # Load YAML config if provided
    if config_path and Path(config_path).exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)

    # Override with environment variables
    env_mapping = {
        "MODEL_NAME": ("model", "name"),
        "MAX_AUDIO_LENGTH": ("model", "max_audio_length"),
        "SAMPLE_RATE": ("model", "sample_rate"),
        "BATCH_SIZE": ("training", "batch_size"),
        "LEARNING_RATE": ("training", "learning_rate"),
        "NUM_EPOCHS": ("training", "num_epochs"),
        "WARMUP_STEPS": ("training", "warmup_steps"),
        "GRADIENT_ACCUMULATION_STEPS": ("training", "gradient_accumulation_steps"),
        "LORA_R": ("lora", "r"),
        "LORA_ALPHA": ("lora", "alpha"),
        "LORA_DROPOUT": ("lora", "dropout"),
        "DATA_DIR": ("paths", "data_dir"),
        "OUTPUT_DIR": ("paths", "output_dir"),
        "LOG_DIR": ("paths", "log_dir"),
        "USE_FP16": ("training", "fp16"),
    }

    for env_key, (section, key) in env_mapping.items():
        value = os.getenv(env_key)
        if value is not None:
            if section not in config:
                config[section] = {}

            # Convert types
            if key in ["batch_size", "num_epochs", "warmup_steps", "r", "alpha",
                       "gradient_accumulation_steps", "max_audio_length", "sample_rate"]:
                value = int(value)
            elif key in ["learning_rate", "dropout"]:
                value = float(value)
            elif key == "fp16":
                value = value.lower() == "true"

            config[section][key] = value

    return config


def get_default_config() -> Dict[str, Any]:
    """Get default configuration."""
    return {
        "model": {
            "name": "openai/whisper-small",
            "max_audio_length": 30,
            "sample_rate": 16000,
        },
        "training": {
            "batch_size": 8,
            "learning_rate": 1e-4,
            "num_epochs": 3,
            "warmup_steps": 500,
            "gradient_accumulation_steps": 2,
            "fp16": True,
        },
        "lora": {
            "r": 32,
            "alpha": 64,
            "dropout": 0.05,
            "target_modules": ["q_proj", "v_proj"],
        },
        "paths": {
            "data_dir": "./data",
            "output_dir": "./models",
            "log_dir": "./logs",
        },
    }

"""Tests for LoRA configuration."""
import pytest

from src.training.lora_config import create_lora_config, count_trainable_parameters


class TestCreateLoraConfig:
    """Tests for create_lora_config function."""

    def test_default_config(self):
        """Test creating LoRA config with defaults."""
        config = create_lora_config()
        assert config.r == 32
        assert config.lora_alpha == 64
        assert config.lora_dropout == 0.05
        assert "q_proj" in config.target_modules
        assert "v_proj" in config.target_modules

    def test_custom_rank(self):
        """Test creating LoRA config with custom rank."""
        config = create_lora_config(r=16, lora_alpha=32)
        assert config.r == 16
        assert config.lora_alpha == 32

    def test_custom_target_modules(self):
        """Test creating LoRA config with custom target modules."""
        modules = ["q_proj", "k_proj"]
        config = create_lora_config(target_modules=modules)
        assert config.target_modules == modules


class TestCountTrainableParameters:
    """Tests for count_trainable_parameters function."""

    def test_count_on_model_dict(self):
        """Test parameter counting on mock model."""
        # Mock a simple parameter count scenario
        class MockModel:
            def parameters(self):
                import torch
                return [
                    torch.nn.Parameter(torch.randn(100, 100), requires_grad=True),
                    torch.nn.Parameter(torch.randn(50, 50), requires_grad=False),
                ]

        model = MockModel()
        trainable, total = count_trainable_parameters(model)
        assert trainable == 10000  # 100x100
        assert total == 12500  # 100x100 + 50x50

"""LoRA configuration for efficient Whisper fine-tuning."""

from peft import LoraConfig, TaskType


def get_lora_config(
    r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    target_modules: list = None,
) -> LoraConfig:
    """
    Get LoRA configuration for Whisper fine-tuning.

    LoRA (Low-Rank Adaptation) allows fine-tuning with minimal memory
    by only training small adapter layers instead of full model weights.

    Args:
        r: LoRA rank (higher = more capacity but more parameters)
        lora_alpha: LoRA alpha scaling factor
        lora_dropout: Dropout probability for LoRA layers
        target_modules: Which modules to apply LoRA to

    Returns:
        LoraConfig instance
    """
    if target_modules is None:
        # Default target modules for Whisper
        # These are the attention projection layers
        target_modules = [
            "q_proj",  # Query projection
            "v_proj",  # Value projection
            "k_proj",  # Key projection
            "out_proj",  # Output projection
        ]

    config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM,
    )

    return config


def print_trainable_parameters(model) -> None:
    """
    Print the number of trainable parameters in the model.

    Useful for verifying LoRA is working correctly.
    """
    trainable_params = 0
    all_params = 0

    for _, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    trainable_pct = 100 * trainable_params / all_params

    print(f"Trainable parameters: {trainable_params:,}")
    print(f"All parameters: {all_params:,}")
    print(f"Trainable %: {trainable_pct:.2f}%")

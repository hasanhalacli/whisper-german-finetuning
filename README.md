# Whisper German Fine-tuning

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/🤗-Transformers-yellow.svg)](https://huggingface.co/transformers/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

Fine-tune OpenAI's Whisper model for German speech recognition using LoRA (Low-Rank Adaptation) for efficient training.

## Features

- **Data Preparation**: Scripts for preparing German speech datasets (Common Voice, custom data)
- **Audio Augmentation**: Generate synthetic training data from limited samples using:
  - Speed perturbation
  - Pitch shifting
  - Background noise injection
  - Room impulse response simulation
- **Efficient Fine-tuning**: LoRA-based training requiring minimal GPU memory
- **Evaluation Pipeline**: WER (Word Error Rate) calculation and model comparison

## Project Structure

```
whisper-german-finetuning/
├── src/
│   ├── data/           # Data loading and preprocessing
│   ├── training/       # Fine-tuning scripts with LoRA
│   ├── evaluation/     # Model evaluation and metrics
│   └── utils/          # Helper functions
├── notebooks/          # Jupyter notebooks for exploration
├── configs/            # Training configurations
├── scripts/            # CLI scripts
└── data/
    ├── raw/            # Original audio files
    ├── processed/      # Preprocessed datasets
    └── augmented/      # Augmented training data
```

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/hasanhalacli/whisper-german-finetuning.git
cd whisper-german-finetuning

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .
```

### Environment Setup

```bash
cp .env.example .env
# Edit .env with your configuration
```

### Prepare Data

```bash
# Download and prepare Common Voice German dataset
python scripts/prepare_data.py --dataset common_voice --language de

# Or use custom data
python scripts/prepare_data.py --input_dir data/raw --output_dir data/processed
```

### Augment Data (Optional)

When training data is limited, generate more samples:

```bash
python scripts/augment_audio.py \
    --input_dir data/processed \
    --output_dir data/augmented \
    --augmentation_factor 3
```

### Fine-tune Model

```bash
python scripts/train.py \
    --model_name openai/whisper-small \
    --dataset_path data/processed \
    --output_dir models/whisper-german-v1 \
    --use_lora \
    --epochs 3
```

### Evaluate

```bash
python scripts/evaluate.py \
    --model_path models/whisper-german-v1 \
    --test_data data/processed/test
```

## Audio Augmentation Techniques

When you have limited German audio data, our augmentation pipeline helps:

| Technique | Description | Use Case |
|-----------|-------------|----------|
| Speed Perturbation | 0.9x - 1.1x speed changes | Simulates different speaking rates |
| Pitch Shifting | ±2 semitones | Simulates different speakers |
| Noise Injection | SNR 10-30dB | Improves robustness |
| Room Simulation | Various reverb profiles | Simulates recording environments |
| SpecAugment | Frequency/time masking | Regularization during training |

## LoRA Configuration

We use LoRA for memory-efficient fine-tuning:

```python
lora_config = LoraConfig(
    r=32,                    # Rank
    lora_alpha=64,           # Alpha scaling
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
)
```

This reduces trainable parameters from ~244M to ~2M while maintaining performance.

## Results

| Model | WER (Common Voice DE) | Training Time |
|-------|----------------------|---------------|
| Whisper Small (base) | 12.4% | - |
| Whisper Small + LoRA | 8.7% | ~2h (1x A100) |

## Requirements

- Python 3.10+
- PyTorch 2.0+
- CUDA 11.8+ (for GPU training)
- 16GB+ GPU memory (or use CPU with longer training time)

## License

MIT License - see [LICENSE](LICENSE) for details.

## Author

**Hasan Halacli** — AI Solution Architect & Technical Lead

[Portfolio](https://www.halacli.com/) · [Blog](https://www.halacli.com/blog.html) · [LinkedIn](https://www.linkedin.com/in/hasan-h-326b5a171/) · [GitHub](https://github.com/hasanhalacli)

> 📖 Production case study: [**Fine-Tuning Whisper for German — ~40% Fewer Errors**](https://www.halacli.com/case-asr-whisper.html)

## Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper)
- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [PEFT (LoRA)](https://github.com/huggingface/peft)
- [Common Voice Dataset](https://commonvoice.mozilla.org/)

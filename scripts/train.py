#!/usr/bin/env python3
"""Training script wrapper.

Usage:
    python scripts/train.py --model_name openai/whisper-small --dataset_path data/processed --output_dir models/whisper-german-v1 --use_lora --epochs 3
"""
from src.training.train import main

if __name__ == "__main__":
    main()

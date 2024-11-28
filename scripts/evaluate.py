#!/usr/bin/env python3
"""Evaluation script wrapper.

Usage:
    python scripts/evaluate.py --model_path models/whisper-german-v1 --test_data data/processed/test
"""
from src.evaluation.evaluate import main

if __name__ == "__main__":
    main()

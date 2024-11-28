#!/usr/bin/env python3
"""Data preparation script wrapper.

Usage:
    python scripts/prepare_data.py --dataset common_voice --language de
    python scripts/prepare_data.py --input_dir data/raw --output_dir data/processed
"""
from src.data.prepare import main

if __name__ == "__main__":
    main()

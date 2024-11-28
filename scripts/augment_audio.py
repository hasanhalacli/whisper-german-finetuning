#!/usr/bin/env python3
"""Audio augmentation script wrapper.

Usage:
    python scripts/augment_audio.py --input_dir data/processed --output_dir data/augmented --augmentation_factor 3
"""
from src.data.augment import main

if __name__ == "__main__":
    main()

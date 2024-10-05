"""Audio utility functions."""

from pathlib import Path
from typing import Tuple, Union

import numpy as np
import soundfile as sf
import librosa


def load_audio(
    path: Union[str, Path],
    target_sr: int = 16000,
) -> Tuple[np.ndarray, int]:
    """
    Load audio file and resample to target sample rate.

    Args:
        path: Path to audio file
        target_sr: Target sample rate (Whisper uses 16kHz)

    Returns:
        Tuple of (audio array, sample rate)
    """
    audio, sr = sf.read(str(path))

    # Convert stereo to mono if needed
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)

    # Resample if needed
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)

    return audio, target_sr


def save_audio(
    audio: np.ndarray,
    path: Union[str, Path],
    sample_rate: int = 16000,
) -> None:
    """
    Save audio array to file.

    Args:
        audio: Audio array
        path: Output path
        sample_rate: Sample rate
    """
    sf.write(str(path), audio, sample_rate)


def resample_audio(
    audio: np.ndarray,
    orig_sr: int,
    target_sr: int = 16000,
) -> np.ndarray:
    """
    Resample audio to target sample rate.

    Args:
        audio: Audio array
        orig_sr: Original sample rate
        target_sr: Target sample rate

    Returns:
        Resampled audio array
    """
    if orig_sr == target_sr:
        return audio

    return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)


def get_audio_duration(path: Union[str, Path]) -> float:
    """
    Get duration of audio file in seconds.

    Args:
        path: Path to audio file

    Returns:
        Duration in seconds
    """
    info = sf.info(str(path))
    return info.duration


def split_audio(
    audio: np.ndarray,
    sample_rate: int,
    chunk_length_s: float = 30.0,
    overlap_s: float = 1.0,
) -> list:
    """
    Split long audio into chunks for processing.

    Whisper works best with audio <= 30 seconds.

    Args:
        audio: Audio array
        sample_rate: Sample rate
        chunk_length_s: Chunk length in seconds
        overlap_s: Overlap between chunks in seconds

    Returns:
        List of audio chunks
    """
    chunk_length = int(chunk_length_s * sample_rate)
    overlap = int(overlap_s * sample_rate)
    step = chunk_length - overlap

    chunks = []
    for start in range(0, len(audio), step):
        end = min(start + chunk_length, len(audio))
        chunk = audio[start:end]

        # Pad last chunk if needed
        if len(chunk) < chunk_length:
            chunk = np.pad(chunk, (0, chunk_length - len(chunk)))

        chunks.append(chunk)

        if end >= len(audio):
            break

    return chunks

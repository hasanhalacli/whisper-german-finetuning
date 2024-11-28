"""Tests for audio utilities."""
import pytest
import numpy as np
from pathlib import Path

from src.utils.audio import resample_audio, get_audio_duration, validate_audio_file


class TestResampleAudio:
    """Tests for resample_audio function."""

    def test_resample_same_rate(self):
        """Test resampling when rates are the same."""
        audio = np.random.randn(16000).astype(np.float32)
        result = resample_audio(audio, orig_sr=16000, target_sr=16000)
        np.testing.assert_array_equal(result, audio)

    def test_resample_downsample(self):
        """Test downsampling audio."""
        audio = np.random.randn(32000).astype(np.float32)
        result = resample_audio(audio, orig_sr=32000, target_sr=16000)
        assert len(result) == 16000

    def test_resample_upsample(self):
        """Test upsampling audio."""
        audio = np.random.randn(8000).astype(np.float32)
        result = resample_audio(audio, orig_sr=8000, target_sr=16000)
        assert len(result) == 16000


class TestGetAudioDuration:
    """Tests for get_audio_duration function."""

    def test_duration_calculation(self):
        """Test duration calculation."""
        audio = np.random.randn(32000).astype(np.float32)
        duration = get_audio_duration(audio, sample_rate=16000)
        assert duration == pytest.approx(2.0, rel=1e-3)


class TestValidateAudioFile:
    """Tests for validate_audio_file function."""

    def test_validate_nonexistent_file(self):
        """Test validation of non-existent file."""
        result = validate_audio_file("/nonexistent/audio.wav")
        assert result is False

    def test_validate_wrong_extension(self, temp_dir: Path):
        """Test validation of wrong file extension."""
        text_file = temp_dir / "test.txt"
        text_file.write_text("not audio")
        result = validate_audio_file(str(text_file))
        assert result is False

"""Audio augmentation for generating more training data from limited samples."""

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf
from audiomentations import (
    Compose,
    AddGaussianNoise,
    TimeStretch,
    PitchShift,
    Shift,
    Gain,
    AddBackgroundNoise,
    RoomSimulator,
)
from tqdm import tqdm


class AudioAugmenter:
    """
    Audio augmentation pipeline for generating synthetic training data.

    When you have limited German audio data, this class helps generate
    more training samples through various audio transformations while
    preserving the transcript accuracy.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        noise_dir: Optional[str] = None,
    ):
        """
        Initialize augmenter with configurable transformations.

        Args:
            sample_rate: Audio sample rate (Whisper uses 16kHz)
            noise_dir: Directory with background noise files (optional)
        """
        self.sample_rate = sample_rate
        self.noise_dir = noise_dir

        # Define augmentation pipelines with different intensities
        self.light_augment = self._create_light_pipeline()
        self.medium_augment = self._create_medium_pipeline()
        self.heavy_augment = self._create_heavy_pipeline()

    def _create_light_pipeline(self) -> Compose:
        """Light augmentation - subtle changes, safe for all data."""
        return Compose([
            Gain(min_gain_db=-3, max_gain_db=3, p=0.5),
            Shift(min_shift=-0.1, max_shift=0.1, p=0.3),
        ])

    def _create_medium_pipeline(self) -> Compose:
        """Medium augmentation - noticeable but natural changes."""
        transforms = [
            TimeStretch(min_rate=0.9, max_rate=1.1, p=0.5),
            PitchShift(min_semitones=-2, max_semitones=2, p=0.5),
            AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=0.4),
            Gain(min_gain_db=-6, max_gain_db=6, p=0.5),
        ]

        # Add background noise if directory provided
        if self.noise_dir and Path(self.noise_dir).exists():
            transforms.append(
                AddBackgroundNoise(
                    sounds_path=self.noise_dir,
                    min_snr_db=15,
                    max_snr_db=30,
                    p=0.3,
                )
            )

        return Compose(transforms)

    def _create_heavy_pipeline(self) -> Compose:
        """Heavy augmentation - significant changes for data diversity."""
        transforms = [
            TimeStretch(min_rate=0.85, max_rate=1.15, p=0.7),
            PitchShift(min_semitones=-4, max_semitones=4, p=0.6),
            AddGaussianNoise(min_amplitude=0.005, max_amplitude=0.03, p=0.5),
            Gain(min_gain_db=-10, max_gain_db=10, p=0.5),
            RoomSimulator(p=0.3),  # Simulate different room acoustics
        ]

        if self.noise_dir and Path(self.noise_dir).exists():
            transforms.append(
                AddBackgroundNoise(
                    sounds_path=self.noise_dir,
                    min_snr_db=10,
                    max_snr_db=25,
                    p=0.4,
                )
            )

        return Compose(transforms)

    def augment(
        self,
        audio: np.ndarray,
        intensity: str = "medium",
    ) -> np.ndarray:
        """
        Apply augmentation to audio array.

        Args:
            audio: Input audio array
            intensity: "light", "medium", or "heavy"

        Returns:
            Augmented audio array
        """
        pipeline = {
            "light": self.light_augment,
            "medium": self.medium_augment,
            "heavy": self.heavy_augment,
        }.get(intensity, self.medium_augment)

        return pipeline(audio, sample_rate=self.sample_rate)

    def augment_file(
        self,
        input_path: str,
        output_path: str,
        intensity: str = "medium",
    ) -> None:
        """
        Augment a single audio file.

        Args:
            input_path: Path to input audio file
            output_path: Path to save augmented audio
            intensity: Augmentation intensity
        """
        audio, sr = sf.read(input_path)

        # Resample if needed
        if sr != self.sample_rate:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)

        # Apply augmentation
        augmented = self.augment(audio, intensity)

        # Save
        sf.write(output_path, augmented, self.sample_rate)

    def augment_dataset(
        self,
        input_dir: str,
        output_dir: str,
        augmentation_factor: int = 3,
        intensities: List[str] = ["light", "medium", "heavy"],
    ) -> None:
        """
        Augment all audio files in a directory.

        Args:
            input_dir: Directory with original audio files
            output_dir: Directory to save augmented files
            augmentation_factor: Number of augmented copies per original
            intensities: List of intensities to cycle through
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        audio_files = list(input_path.glob("*.wav")) + list(input_path.glob("*.mp3"))

        print(f"Found {len(audio_files)} audio files")
        print(f"Will generate {len(audio_files) * augmentation_factor} augmented samples")

        for audio_file in tqdm(audio_files, desc="Augmenting"):
            # Copy original
            original_output = output_path / audio_file.name
            audio, sr = sf.read(str(audio_file))
            if sr != self.sample_rate:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
            sf.write(str(original_output), audio, self.sample_rate)

            # Generate augmented versions
            for i in range(augmentation_factor):
                intensity = intensities[i % len(intensities)]
                augmented = self.augment(audio, intensity)

                aug_name = f"{audio_file.stem}_aug{i+1}_{intensity}{audio_file.suffix}"
                sf.write(str(output_path / aug_name), augmented, self.sample_rate)

        print(f"Augmentation complete! Files saved to {output_path}")


def generate_from_tts(
    texts: List[str],
    output_dir: str,
    voice: str = "de-DE-Wavenet-A",
) -> List[str]:
    """
    Generate synthetic audio from text using TTS.

    This is useful when you have transcripts but limited audio.
    Note: Requires Google Cloud TTS or similar service.

    Args:
        texts: List of German text sentences
        output_dir: Directory to save generated audio
        voice: TTS voice to use

    Returns:
        List of generated audio file paths
    """
    # This is a placeholder - in production, integrate with:
    # - Google Cloud TTS
    # - Azure Speech Services
    # - Amazon Polly
    # - Coqui TTS (open source)

    print("TTS generation requires API setup. See .env.example for configuration.")
    print("Supported services: Google Cloud TTS, Azure Speech, Amazon Polly")

    raise NotImplementedError(
        "Configure TTS service in .env and implement generate_from_tts()"
    )


def main():
    """CLI entry point for audio augmentation."""
    parser = argparse.ArgumentParser(description="Augment audio data for training")
    parser.add_argument("--input_dir", type=str, required=True, help="Input audio directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument(
        "--augmentation_factor",
        type=int,
        default=3,
        help="Number of augmented copies per original",
    )
    parser.add_argument(
        "--noise_dir",
        type=str,
        help="Directory with background noise files",
    )
    parser.add_argument(
        "--sample_rate",
        type=int,
        default=16000,
        help="Audio sample rate",
    )

    args = parser.parse_args()

    augmenter = AudioAugmenter(
        sample_rate=args.sample_rate,
        noise_dir=args.noise_dir,
    )

    augmenter.augment_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        augmentation_factor=args.augmentation_factor,
    )


if __name__ == "__main__":
    main()

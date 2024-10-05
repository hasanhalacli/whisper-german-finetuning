"""Data preparation for Whisper fine-tuning."""

import argparse
from pathlib import Path
from typing import Optional

from datasets import load_dataset, Audio, Dataset
from transformers import WhisperProcessor
from tqdm import tqdm


def prepare_common_voice(
    language: str = "de",
    output_dir: str = "data/processed",
    processor_name: str = "openai/whisper-small",
    max_samples: Optional[int] = None,
) -> Dataset:
    """
    Download and prepare Common Voice dataset for fine-tuning.

    Args:
        language: Language code (default: "de" for German)
        output_dir: Directory to save processed data
        processor_name: Whisper processor to use
        max_samples: Maximum samples to process (None for all)

    Returns:
        Processed dataset ready for training
    """
    print(f"Loading Common Voice dataset for {language}...")

    # Load dataset
    dataset = load_dataset(
        "mozilla-foundation/common_voice_13_0",
        language,
        split="train",
        trust_remote_code=True,
    )

    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    # Load processor
    processor = WhisperProcessor.from_pretrained(processor_name)

    # Resample to 16kHz
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

    def prepare_sample(batch):
        """Process a single sample."""
        audio = batch["audio"]

        # Extract features
        batch["input_features"] = processor.feature_extractor(
            audio["array"],
            sampling_rate=audio["sampling_rate"],
        ).input_features[0]

        # Encode labels
        batch["labels"] = processor.tokenizer(batch["sentence"]).input_ids

        return batch

    print("Processing samples...")
    dataset = dataset.map(
        prepare_sample,
        remove_columns=dataset.column_names,
        num_proc=4,
    )

    # Save to disk
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output_path / "common_voice_de"))

    print(f"Dataset saved to {output_path / 'common_voice_de'}")
    return dataset


def prepare_custom_data(
    input_dir: str,
    output_dir: str,
    processor_name: str = "openai/whisper-small",
    transcript_file: str = "transcripts.csv",
) -> Dataset:
    """
    Prepare custom audio data for fine-tuning.

    Expected input structure:
        input_dir/
            audio/
                001.wav
                002.wav
                ...
            transcripts.csv  (columns: file_name, transcript)

    Args:
        input_dir: Directory containing audio files and transcripts
        output_dir: Directory to save processed data
        processor_name: Whisper processor to use
        transcript_file: Name of transcript CSV file

    Returns:
        Processed dataset ready for training
    """
    import pandas as pd
    import soundfile as sf

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # Load transcripts
    transcripts = pd.read_csv(input_path / transcript_file)

    # Load processor
    processor = WhisperProcessor.from_pretrained(processor_name)

    processed_samples = []

    print("Processing custom audio files...")
    for _, row in tqdm(transcripts.iterrows(), total=len(transcripts)):
        audio_path = input_path / "audio" / row["file_name"]

        if not audio_path.exists():
            print(f"Warning: {audio_path} not found, skipping...")
            continue

        # Load audio
        audio_array, sr = sf.read(str(audio_path))

        # Resample if necessary
        if sr != 16000:
            import librosa
            audio_array = librosa.resample(audio_array, orig_sr=sr, target_sr=16000)

        # Extract features
        input_features = processor.feature_extractor(
            audio_array,
            sampling_rate=16000,
        ).input_features[0]

        # Encode labels
        labels = processor.tokenizer(row["transcript"]).input_ids

        processed_samples.append({
            "input_features": input_features,
            "labels": labels,
        })

    # Create dataset
    dataset = Dataset.from_list(processed_samples)

    # Save to disk
    output_path.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output_path / "custom_data"))

    print(f"Dataset saved to {output_path / 'custom_data'}")
    return dataset


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Prepare data for Whisper fine-tuning")
    parser.add_argument(
        "--dataset",
        type=str,
        default="common_voice",
        choices=["common_voice", "custom"],
        help="Dataset to prepare",
    )
    parser.add_argument("--language", type=str, default="de", help="Language code")
    parser.add_argument("--input_dir", type=str, help="Input directory for custom data")
    parser.add_argument("--output_dir", type=str, default="data/processed", help="Output directory")
    parser.add_argument("--max_samples", type=int, help="Maximum samples to process")
    parser.add_argument(
        "--processor",
        type=str,
        default="openai/whisper-small",
        help="Whisper processor name",
    )

    args = parser.parse_args()

    if args.dataset == "common_voice":
        prepare_common_voice(
            language=args.language,
            output_dir=args.output_dir,
            processor_name=args.processor,
            max_samples=args.max_samples,
        )
    else:
        if not args.input_dir:
            raise ValueError("--input_dir required for custom dataset")
        prepare_custom_data(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            processor_name=args.processor,
        )


if __name__ == "__main__":
    main()

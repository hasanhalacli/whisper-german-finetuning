"""Evaluation module for Whisper models."""

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import torch
from datasets import load_from_disk
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import PeftModel
import evaluate
from tqdm import tqdm


class WhisperEvaluator:
    """Evaluator for Whisper speech recognition models."""

    def __init__(
        self,
        model_path: str,
        base_model: str = "openai/whisper-small",
        is_lora: bool = True,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        """
        Initialize evaluator.

        Args:
            model_path: Path to fine-tuned model or LoRA adapter
            base_model: Base model name (for LoRA)
            is_lora: Whether the model is a LoRA adapter
            device: Device to use
        """
        self.device = device

        # Load processor
        self.processor = WhisperProcessor.from_pretrained(model_path)

        # Load model
        if is_lora:
            print(f"Loading base model: {base_model}")
            base = WhisperForConditionalGeneration.from_pretrained(base_model)
            print(f"Loading LoRA adapter from: {model_path}")
            self.model = PeftModel.from_pretrained(base, model_path)
        else:
            print(f"Loading model from: {model_path}")
            self.model = WhisperForConditionalGeneration.from_pretrained(model_path)

        self.model.to(device)
        self.model.eval()

        # Load WER metric
        self.wer_metric = evaluate.load("wer")

    def transcribe(self, audio_array, sampling_rate: int = 16000) -> str:
        """
        Transcribe a single audio sample.

        Args:
            audio_array: Audio waveform as numpy array
            sampling_rate: Audio sampling rate

        Returns:
            Transcribed text
        """
        # Process audio
        input_features = self.processor(
            audio_array,
            sampling_rate=sampling_rate,
            return_tensors="pt",
        ).input_features.to(self.device)

        # Generate transcription
        with torch.no_grad():
            predicted_ids = self.model.generate(input_features)

        # Decode
        transcription = self.processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True,
        )[0]

        return transcription

    def evaluate_dataset(
        self,
        dataset_path: str,
        max_samples: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Evaluate model on a dataset.

        Args:
            dataset_path: Path to evaluation dataset
            max_samples: Maximum samples to evaluate

        Returns:
            Dictionary with evaluation metrics
        """
        print(f"Loading dataset from {dataset_path}")
        dataset = load_from_disk(dataset_path)

        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        predictions = []
        references = []

        print("Running evaluation...")
        for sample in tqdm(dataset):
            # Get input features
            input_features = torch.tensor(sample["input_features"]).unsqueeze(0)
            input_features = input_features.to(self.device)

            # Generate prediction
            with torch.no_grad():
                predicted_ids = self.model.generate(input_features)

            # Decode prediction
            pred_text = self.processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True,
            )[0]

            # Decode reference
            ref_ids = sample["labels"]
            ref_ids = [id for id in ref_ids if id != -100]  # Remove padding
            ref_text = self.processor.decode(ref_ids, skip_special_tokens=True)

            predictions.append(pred_text)
            references.append(ref_text)

        # Calculate WER
        wer = self.wer_metric.compute(predictions=predictions, references=references)

        results = {
            "wer": wer,
            "num_samples": len(predictions),
        }

        print(f"\nResults:")
        print(f"  WER: {wer:.4f} ({wer * 100:.2f}%)")
        print(f"  Samples evaluated: {len(predictions)}")

        return results

    def compare_models(
        self,
        other_model_path: str,
        dataset_path: str,
        max_samples: Optional[int] = 100,
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare this model with another model.

        Args:
            other_model_path: Path to model to compare with
            dataset_path: Path to evaluation dataset
            max_samples: Maximum samples to evaluate

        Returns:
            Comparison results
        """
        print("Evaluating current model...")
        current_results = self.evaluate_dataset(dataset_path, max_samples)

        print(f"\nEvaluating comparison model: {other_model_path}")
        other_evaluator = WhisperEvaluator(
            model_path=other_model_path,
            is_lora=False,
            device=self.device,
        )
        other_results = other_evaluator.evaluate_dataset(dataset_path, max_samples)

        improvement = (other_results["wer"] - current_results["wer"]) / other_results["wer"]

        print(f"\n{'='*50}")
        print("Comparison Results:")
        print(f"{'='*50}")
        print(f"Base model WER:      {other_results['wer']:.4f} ({other_results['wer']*100:.2f}%)")
        print(f"Fine-tuned WER:      {current_results['wer']:.4f} ({current_results['wer']*100:.2f}%)")
        print(f"Improvement:         {improvement*100:.2f}%")

        return {
            "fine_tuned": current_results,
            "base": other_results,
            "improvement": improvement,
        }


def main():
    """CLI entry point for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate Whisper model")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to model or LoRA adapter",
    )
    parser.add_argument(
        "--test_data",
        type=str,
        required=True,
        help="Path to test dataset",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="openai/whisper-small",
        help="Base model (for LoRA)",
    )
    parser.add_argument(
        "--is_lora",
        action="store_true",
        help="Whether model is LoRA adapter",
    )
    parser.add_argument(
        "--compare_base",
        action="store_true",
        help="Compare with base model",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        help="Max samples to evaluate",
    )

    args = parser.parse_args()

    evaluator = WhisperEvaluator(
        model_path=args.model_path,
        base_model=args.base_model,
        is_lora=args.is_lora,
    )

    if args.compare_base:
        evaluator.compare_models(
            other_model_path=args.base_model,
            dataset_path=args.test_data,
            max_samples=args.max_samples,
        )
    else:
        evaluator.evaluate_dataset(
            dataset_path=args.test_data,
            max_samples=args.max_samples,
        )


if __name__ == "__main__":
    main()

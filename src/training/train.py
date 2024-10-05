"""Training script for Whisper fine-tuning with LoRA."""

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from datasets import load_from_disk
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
from peft import get_peft_model, prepare_model_for_kbit_training

from .lora_config import get_lora_config, print_trainable_parameters


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Data collator for Whisper training."""

    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        # Split inputs and labels
        input_features = [
            {"input_features": feature["input_features"]} for feature in features
        ]
        label_features = [{"input_ids": feature["labels"]} for feature in features]

        # Pad input features
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        # Pad labels
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Replace padding with -100 for loss calculation
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Remove BOS token if present
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels

        return batch


class WhisperTrainer:
    """Trainer for Whisper fine-tuning with LoRA support."""

    def __init__(
        self,
        model_name: str = "openai/whisper-small",
        use_lora: bool = True,
        lora_r: int = 32,
        lora_alpha: int = 64,
        device: str = "auto",
    ):
        """
        Initialize Whisper trainer.

        Args:
            model_name: Pretrained model name/path
            use_lora: Whether to use LoRA for efficient training
            lora_r: LoRA rank
            lora_alpha: LoRA alpha scaling
            device: Device to use ("auto", "cuda", "cpu")
        """
        self.model_name = model_name
        self.use_lora = use_lora

        # Load processor
        self.processor = WhisperProcessor.from_pretrained(model_name)

        # Load model
        print(f"Loading model: {model_name}")
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map=device if device != "auto" else None,
        )

        # Apply LoRA if requested
        if use_lora:
            print("Applying LoRA configuration...")
            lora_config = get_lora_config(r=lora_r, lora_alpha=lora_alpha)
            self.model = prepare_model_for_kbit_training(self.model)
            self.model = get_peft_model(self.model, lora_config)
            print_trainable_parameters(self.model)

        # Set language and task
        self.model.generation_config.language = "german"
        self.model.generation_config.task = "transcribe"
        self.model.generation_config.forced_decoder_ids = None

    def train(
        self,
        train_dataset_path: str,
        eval_dataset_path: Optional[str] = None,
        output_dir: str = "models/whisper-german",
        num_epochs: int = 3,
        batch_size: int = 8,
        learning_rate: float = 1e-4,
        warmup_steps: int = 500,
        gradient_accumulation_steps: int = 2,
        fp16: bool = True,
        logging_steps: int = 100,
        eval_steps: int = 500,
        save_steps: int = 500,
    ) -> None:
        """
        Train the model.

        Args:
            train_dataset_path: Path to training dataset
            eval_dataset_path: Path to evaluation dataset (optional)
            output_dir: Directory to save model checkpoints
            num_epochs: Number of training epochs
            batch_size: Batch size per device
            learning_rate: Learning rate
            warmup_steps: Number of warmup steps
            gradient_accumulation_steps: Gradient accumulation steps
            fp16: Use mixed precision training
            logging_steps: Log every N steps
            eval_steps: Evaluate every N steps
            save_steps: Save checkpoint every N steps
        """
        # Load datasets
        print(f"Loading training data from {train_dataset_path}")
        train_dataset = load_from_disk(train_dataset_path)

        eval_dataset = None
        if eval_dataset_path:
            print(f"Loading evaluation data from {eval_dataset_path}")
            eval_dataset = load_from_disk(eval_dataset_path)

        # Data collator
        data_collator = DataCollatorSpeechSeq2SeqWithPadding(
            processor=self.processor,
            decoder_start_token_id=self.model.config.decoder_start_token_id,
        )

        # Training arguments
        training_args = Seq2SeqTrainingArguments(
            output_dir=output_dir,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            warmup_steps=warmup_steps,
            num_train_epochs=num_epochs,
            fp16=fp16 and torch.cuda.is_available(),
            evaluation_strategy="steps" if eval_dataset else "no",
            eval_steps=eval_steps if eval_dataset else None,
            save_strategy="steps",
            save_steps=save_steps,
            logging_steps=logging_steps,
            load_best_model_at_end=True if eval_dataset else False,
            metric_for_best_model="wer" if eval_dataset else None,
            greater_is_better=False,
            push_to_hub=False,
            report_to=["tensorboard"],
            remove_unused_columns=False,
            label_names=["labels"],
        )

        # Initialize trainer
        trainer = Seq2SeqTrainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=self.processor.feature_extractor,
        )

        # Train
        print("Starting training...")
        trainer.train()

        # Save final model
        print(f"Saving model to {output_dir}")
        trainer.save_model(output_dir)
        self.processor.save_pretrained(output_dir)

        if self.use_lora:
            # Save LoRA adapter separately
            self.model.save_pretrained(output_dir)

        print("Training complete!")


def main():
    """CLI entry point for training."""
    parser = argparse.ArgumentParser(description="Fine-tune Whisper for German")
    parser.add_argument(
        "--model_name",
        type=str,
        default="openai/whisper-small",
        help="Pretrained model name",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Path to training dataset",
    )
    parser.add_argument(
        "--eval_dataset_path",
        type=str,
        help="Path to evaluation dataset",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models/whisper-german",
        help="Output directory",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--use_lora", action="store_true", help="Use LoRA")
    parser.add_argument("--lora_r", type=int, default=32, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=64, help="LoRA alpha")
    parser.add_argument("--no_fp16", action="store_true", help="Disable FP16")

    args = parser.parse_args()

    trainer = WhisperTrainer(
        model_name=args.model_name,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    )

    trainer.train(
        train_dataset_path=args.dataset_path,
        eval_dataset_path=args.eval_dataset_path,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        fp16=not args.no_fp16,
    )


if __name__ == "__main__":
    main()

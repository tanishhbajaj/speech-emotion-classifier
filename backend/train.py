"""
Training script for emotion classification model
"""
import argparse
import logging
import os
import random
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from datasets import Dataset, load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from sklearn.preprocessing import LabelEncoder

from app.core.config import settings
from app.core.logging import setup_logging


# Setup logging
setup_logging()
logger = logging.getLogger(__name__)

# Emotion labels
EMOTION_LABELS = [
    "joy",
    "sadness", 
    "anger",
    "fear",
    "surprise",
    "disgust",
    "neutral"
]


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_goemotions_dataset() -> Tuple[Dataset, Dataset]:
    """Load GoEmotions dataset from Hugging Face"""
    logger.info("Loading GoEmotions dataset...")
    
    # Load dataset
    dataset = load_dataset("go_emotions", "simplified")
    
    # Filter to our emotion labels
    def filter_emotions(example):
        return example["labels"][0] in EMOTION_LABELS
    
    train_dataset = dataset["train"].filter(filter_emotions)
    test_dataset = dataset["test"].filter(filter_emotions)
    
    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Test samples: {len(test_dataset)}")
    
    return train_dataset, test_dataset


def prepare_dataset(dataset: Dataset, tokenizer, max_length: int = 512) -> Dataset:
    """Prepare dataset for training"""
    def tokenize_function(examples):
        # Tokenize texts
        tokenized = tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )
        
        # Convert labels to integers
        label_encoder = LabelEncoder()
        label_encoder.fit(EMOTION_LABELS)
        
        labels = []
        for label_list in examples["labels"]:
            # Take first label (GoEmotions can have multiple labels)
            label = label_list[0] if label_list else "neutral"
            labels.append(label_encoder.transform([label])[0])
        
        tokenized["labels"] = labels
        return tokenized
    
    return dataset.map(tokenize_function, batched=True)


def compute_metrics(eval_pred):
    """Compute metrics for evaluation"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="weighted"
    )
    accuracy = accuracy_score(labels, predictions)
    
    return {
        "accuracy": accuracy,
        "f1": f1,
        "precision": precision,
        "recall": recall
    }


def train_model(
    model_name: str = "distilroberta-base",
    output_dir: str = "./models/emotion_classifier",
    num_epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 512,
    seed: int = 42
) -> None:
    """Train emotion classification model"""
    
    # Set seed for reproducibility
    set_seed(seed)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Training model: {model_name}")
    logger.info(f"Output directory: {output_dir}")
    
    # Load tokenizer and model
    logger.info("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(EMOTION_LABELS),
        id2label={i: label for i, label in enumerate(EMOTION_LABELS)},
        label2id={label: i for i, label in enumerate(EMOTION_LABELS)}
    )
    
    # Load and prepare dataset
    train_dataset, test_dataset = load_goemotions_dataset()
    train_dataset = prepare_dataset(train_dataset, tokenizer, max_length)
    test_dataset = prepare_dataset(test_dataset, tokenizer, max_length)
    
    # Data collator
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        logging_dir=f"{output_dir}/logs",
        logging_steps=100,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        warmup_steps=500,
        fp16=torch.cuda.is_available(),
        dataloader_pin_memory=False,
        report_to=None,  # Disable wandb/tensorboard
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    # Train model
    logger.info("Starting training...")
    trainer.train()
    
    # Evaluate model
    logger.info("Evaluating model...")
    eval_results = trainer.evaluate()
    
    # Save model and tokenizer
    logger.info("Saving model...")
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    
    # Save training results
    results = {
        "model_name": model_name,
        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "max_length": max_length,
        "seed": seed,
        "eval_results": eval_results,
        "emotion_labels": EMOTION_LABELS
    }
    
    with open(output_path / "training_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    # Print results
    logger.info("Training completed!")
    logger.info(f"Final evaluation results: {eval_results}")
    
    # Detailed classification report
    predictions = trainer.predict(test_dataset)
    y_pred = np.argmax(predictions.predictions, axis=1)
    y_true = predictions.label_ids
    
    report = classification_report(
        y_true, y_pred, 
        target_names=EMOTION_LABELS,
        output_dict=True
    )
    
    logger.info("Classification Report:")
    for emotion in EMOTION_LABELS:
        if emotion in report:
            logger.info(f"{emotion}: precision={report[emotion]['precision']:.3f}, "
                       f"recall={report[emotion]['recall']:.3f}, "
                       f"f1={report[emotion]['f1-score']:.3f}")


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description="Train emotion classification model")
    parser.add_argument("--model_name", default="distilroberta-base", 
                       help="Base model name")
    parser.add_argument("--output_dir", default="./models/emotion_classifier",
                       help="Output directory for trained model")
    parser.add_argument("--num_epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16,
                       help="Training batch size")
    parser.add_argument("--learning_rate", type=float, default=2e-5,
                       help="Learning rate")
    parser.add_argument("--max_length", type=int, default=512,
                       help="Maximum sequence length")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
    args = parser.parse_args()
    
    # Check for GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Train model
    train_model(
        model_name=args.model_name,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        seed=args.seed
    )


if __name__ == "__main__":
    main()

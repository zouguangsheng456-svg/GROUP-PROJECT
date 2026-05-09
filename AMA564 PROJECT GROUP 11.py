"""
Benchmarking Lightweight Pretrained Transformers for News Topic Classification
Starter script for AG News benchmark paper.

Models:
- distilbert-base-uncased
- bert-base-uncased
- roberta-base

Requirements:
pip install transformers datasets evaluate scikit-learn accelerate torch pandas matplotlib

Example:
python benchmark_agnews.py --model_name distilbert-base-uncased --output_dir runs/distilbert
python benchmark_agnews.py --model_name bert-base-uncased --output_dir runs/bert
python benchmark_agnews.py --model_name FacebookAI/roberta-base --output_dir runs/roberta
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def save_confusion_matrix(y_true, y_pred, output_path: Path):
    cm = confusion_matrix(y_true, y_pred)
    payload = {
        "labels": LABEL_NAMES,
        "confusion_matrix": cm.tolist(),
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main(args):
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load dataset
    dataset = load_dataset("ag_news")

    # 2) Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_length,
        )

    tokenized = dataset.map(tokenize_fn, batched=True)
    tokenized = tokenized.remove_columns(["text"])
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format("torch")

    # Optional: use a smaller training subset for quick debugging
    if args.train_subset > 0:
        tokenized["train"] = tokenized["train"].shuffle(seed=args.seed).select(range(args.train_subset))
    if args.test_subset > 0:
        tokenized["test"] = tokenized["test"].shuffle(seed=args.seed).select(range(args.test_subset))

    # 3) Load model
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=4,
        id2label={i: name for i, name in enumerate(LABEL_NAMES)},
        label2id={name: i for i, name in enumerate(LABEL_NAMES)},
    )

    parameter_count = count_parameters(model)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 4) Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=100,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to="none",
        save_total_limit=1,
        seed=args.seed,
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # 5) Train
    train_start = time.perf_counter()
    trainer.train()
    train_seconds = time.perf_counter() - train_start

    # 6) Evaluate
    eval_start = time.perf_counter()
    eval_metrics = trainer.evaluate()
    eval_seconds = time.perf_counter() - eval_start

    # 7) Predict for confusion matrix
    predictions = trainer.predict(tokenized["test"])
    logits = predictions.predictions
    y_true = predictions.label_ids
    y_pred = np.argmax(logits, axis=-1)

    save_confusion_matrix(y_true, y_pred, output_dir / "confusion_matrix.json")

    # 8) Save metrics
    final_metrics = {
        "model_name": args.model_name,
        "parameter_count": int(parameter_count),
        "train_seconds": float(train_seconds),
        "eval_seconds": float(eval_seconds),
        "accuracy": float(eval_metrics["eval_accuracy"]),
        "macro_f1": float(eval_metrics["eval_macro_f1"]),
        "num_train_examples": int(len(tokenized["train"])),
        "num_test_examples": int(len(tokenized["test"])),
        "max_length": int(args.max_length),
        "epochs": float(args.epochs),
        "learning_rate": float(args.learning_rate),
        "train_batch_size": int(args.train_batch_size),
        "eval_batch_size": int(args.eval_batch_size),
        "seed": int(args.seed),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
    }

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

    trainer.save_model(str(output_dir / "best_model"))
    tokenizer.save_pretrained(str(output_dir / "best_model"))

    print(json.dumps(final_metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--train_batch_size", type=int, default=16)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)

    # Optional debug switches
    parser.add_argument("--train_subset", type=int, default=0, help="0 means use full train split")
    parser.add_argument("--test_subset", type=int, default=0, help="0 means use full test split")

    args = parser.parse_args()
    main(args)

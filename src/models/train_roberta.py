import os
import numpy as np
from dataclasses import dataclass

from datasets import DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import evaluate

from src.utils.seed import set_seed

acc_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

@dataclass
class TrainConfig:
    checkpoint: str = "roberta-base"
    max_length: int = 128
    batch_size: int = 32
    lr: float = 2e-5
    epochs: int = 2
    seed: int = 42
    output_dir: str = "results/model_roberta"

def tokenize_data(dataset: DatasetDict, tokenizer, text_col: str, max_length: int):
    def encode(batch):
        return tokenizer(batch[text_col], truncation=True, padding="max_length", max_length=max_length)
    return dataset.map(encode, batched=True)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": acc_metric.compute(predictions=predictions, references=labels)["accuracy"],
        "macro_f1": f1_metric.compute(predictions=predictions, references=labels, average="macro")["f1"],
    }

def train(dataset: DatasetDict, text_col: str, label_col: str, cfg: TrainConfig):
    set_seed(cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(cfg.checkpoint)
    n_labels = len(set(dataset["train"][label_col]))
    model = AutoModelForSequenceClassification.from_pretrained(cfg.checkpoint, num_labels=n_labels)

    tokenized = tokenize_data(dataset, tokenizer, text_col, cfg.max_length)
    tokenized = tokenized.rename_column(label_col, "labels")
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    train_args = TrainingArguments(
        output_dir=cfg.output_dir,
        learning_rate=cfg.lr,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        num_train_epochs=cfg.epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to="none",
        seed=cfg.seed,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    return cfg.output_dir

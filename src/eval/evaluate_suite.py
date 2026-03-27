import csv
import json
import numpy as np

from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer

import evaluate
from src.perturb.perturbations import PERTURBATIONS
from src.utils.seed import set_seed

acc = evaluate.load("accuracy")
f1 = evaluate.load("f1")

def calc_metrics(logits, labels):
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": acc.compute(predictions=predictions, references=labels)["accuracy"],
        "macro_f1": f1.compute(predictions=predictions, references=labels, average="macro")["f1"],
    }

def evaluate_clean_and_perturbed(test_dataset, model_dir, text_col, label_col, suite_config, seed, output_path, max_length):
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    def tokenize(batch):
        return tokenizer(batch[text_col], truncation=True, padding="max_length", max_length=max_length)

    test_data = test_dataset.map(tokenize, batched=True)
    test_data = test_data.rename_column(label_col, "labels")
    test_data.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    trainer = Trainer(model=model, tokenizer=tokenizer)
    base_logits = trainer.predict(test_data).predictions
    true_labels = np.array(test_data["labels"])
    baseline = calc_metrics(base_logits, true_labels)

    results = []
    results.append({
        "condition": "clean",
        **baseline,
        "robustness_ratio": 1.0,
        "details": json.dumps({}),
    })

    for p_config in suite_config["perturbations"]:
        name = p_config["name"]
        run_perturbation = PERTURBATIONS[name]

        def apply(example):
            text = example[text_col]
            if name == "typos":
                modified = run_perturbation(text, prob=float(p_config["prob"]), max_edits_per_word=int(p_config["max_edits_per_word"]))
            elif name == "punct":
                modified = run_perturbation(text, prob=float(p_config["prob"]), mode=str(p_config["mode"]))
            elif name == "emoji":
                modified = run_perturbation(text, prob=float(p_config["prob"]), mode=str(p_config["mode"]))
            else:
                modified = run_perturbation(text, prob=float(p_config["prob"]))
            example[text_col] = modified
            return example

        perturbed_dataset = test_dataset.map(apply)
        perturbed_dataset = perturbed_dataset.map(tokenize, batched=True)
        perturbed_dataset = perturbed_dataset.rename_column(label_col, "labels")
        perturbed_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

        logits = trainer.predict(perturbed_dataset).predictions
        labels = np.array(perturbed_dataset["labels"])
        scores = calc_metrics(logits, labels)
        ratio = (scores["macro_f1"] / baseline["macro_f1"]) if baseline["macro_f1"] > 0 else 0.0

        results.append({
            "condition": name,
            **scores,
            "robustness_ratio": ratio,
            "details": json.dumps(p_config),
        })

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    return results

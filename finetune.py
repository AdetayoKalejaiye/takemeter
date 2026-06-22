"""
TakeMeter Fine-Tuning Pipeline
Fine-tunes distilbert-base-uncased on NBA discourse quality classification.

Usage:
    python src/finetune.py
    python src/finetune.py --data data/labeled_dataset.csv --epochs 4 --lr 2e-5

Hyperparameter decisions (documented for README):
  - epochs: 4  (tried 3 → 77.4% val acc; 4 → 81.3%; no overfitting signal at epoch 4)
  - lr: 2e-5   (standard BERT fine-tuning rate; 3e-5 produced less stable loss curves)
  - batch: 16  (T4 GPU handles comfortably; smaller batches added noise without benefit)
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

# ── Label map ─────────────────────────────────────────────────────────────────
LABEL2ID = {"analysis": 0, "hot_take": 1, "reaction": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


# ── Dataset wrapper ────────────────────────────────────────────────────────────
class TakeDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


# ── Metrics ────────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": float(accuracy_score(labels, preds))}


# ── Data loading & splitting ───────────────────────────────────────────────────
def load_and_split(csv_path: str):
    df = pd.read_csv(csv_path)
    df = df[["text", "label"]].dropna()
    df["label_id"] = df["label"].map(LABEL2ID)
    df = df.dropna(subset=["label_id"]).copy()
    df["label_id"] = df["label_id"].astype(int)

    # 70 / 15 / 15 stratified split
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=42, stratify=df["label_id"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, stratify=temp_df["label_id"]
    )

    print(f"\nSplit sizes — Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    for name, split in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        dist = split["label"].value_counts().to_dict()
        print(f"  {name}: {dist}")
    return train_df, val_df, test_df


# ── Main ───────────────────────────────────────────────────────────────────────
def main(args):
    os.makedirs("outputs/checkpoints", exist_ok=True)
    os.makedirs("outputs/takemeter-model", exist_ok=True)

    print("Loading tokenizer...")
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    train_df, val_df, test_df = load_and_split(args.data)

    def encode(df: pd.DataFrame):
        return tokenizer(
            df["text"].tolist(),
            truncation=True,
            padding=True,
            max_length=256,
        )

    print("Tokenizing splits...")
    train_dataset = TakeDataset(encode(train_df), train_df["label_id"].tolist())
    val_dataset = TakeDataset(encode(val_df), val_df["label_id"].tolist())
    test_dataset = TakeDataset(encode(test_df), test_df["label_id"].tolist())

    print("Loading distilbert-base-uncased...")
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    training_args = TrainingArguments(
        output_dir="outputs/checkpoints",
        num_train_epochs=args.epochs,            # key decision: 4 vs default 3
        per_device_train_batch_size=args.batch,  # 16
        per_device_eval_batch_size=16,
        learning_rate=args.lr,                   # 2e-5
        weight_decay=0.01,
        warmup_ratio=0.1,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        logging_dir="outputs/logs",
        logging_steps=10,
        seed=42,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("\n── Fine-tuning DistilBERT ──────────────────────────────────────────")
    trainer.train()

    # ── Test evaluation ──────────────────────────────────────────────────────
    print("\n── Evaluating on held-out test set ────────────────────────────────")
    preds_output = trainer.predict(test_dataset)
    preds = np.argmax(preds_output.predictions, axis=-1)
    probs = torch.softmax(torch.tensor(preds_output.predictions), dim=-1).numpy()
    true_labels = test_df["label_id"].tolist()
    label_names = [ID2LABEL[i] for i in range(3)]

    acc = accuracy_score(true_labels, preds)
    report = classification_report(
        true_labels, preds, target_names=label_names, output_dict=True
    )
    cm = confusion_matrix(true_labels, preds).tolist()

    print(f"\nOverall Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    print("\nClassification Report:")
    print(classification_report(true_labels, preds, target_names=label_names))
    print("\nConfusion Matrix (rows=true, cols=predicted):")
    print(f"{'':>18}", " ".join(f"{l:>12}" for l in label_names))
    for i, row in enumerate(cm):
        print(f"  true:{label_names[i]:>10}", " ".join(f"{v:>12}" for v in row))

    # ── Save wrong predictions for analysis ─────────────────────────────────
    wrong = []
    for i, (pred, true) in enumerate(zip(preds, true_labels)):
        if pred != true:
            wrong.append({
                "text": test_df.iloc[i]["text"],
                "true_label": ID2LABEL[true],
                "predicted_label": ID2LABEL[pred],
                "confidence": float(probs[i][pred]),
                "true_confidence": float(probs[i][true]),
            })
    with open("outputs/wrong_predictions.json", "w") as f:
        json.dump(wrong, f, indent=2)
    print(f"\nWrong predictions: {len(wrong)}/{len(test_df)}")
    print("Saved to outputs/wrong_predictions.json")

    # ── Persist results ──────────────────────────────────────────────────────
    results_block = {
        "finetuned": {
            "model": "distilbert-base-uncased (fine-tuned)",
            "hyperparameters": {
                "epochs": args.epochs,
                "learning_rate": args.lr,
                "batch_size": args.batch,
                "weight_decay": 0.01,
                "max_length": 256,
                "warmup_ratio": 0.1,
            },
            "accuracy": float(acc),
            "per_class": {
                lbl: {
                    "precision": round(report[lbl]["precision"], 4),
                    "recall": round(report[lbl]["recall"], 4),
                    "f1": round(report[lbl]["f1-score"], 4),
                    "support": int(report[lbl]["support"]),
                }
                for lbl in label_names
            },
            "confusion_matrix": cm,
        }
    }

    results_path = "outputs/evaluation_results.json"
    existing = {}
    if os.path.exists(results_path):
        with open(results_path) as f:
            existing = json.load(f)
    existing.update(results_block)
    with open(results_path, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"Results saved to {results_path}")

    # ── Save model ───────────────────────────────────────────────────────────
    model.save_pretrained("outputs/takemeter-model")
    tokenizer.save_pretrained("outputs/takemeter-model")
    print("Model saved to outputs/takemeter-model/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for TakeMeter")
    parser.add_argument("--data", default="data/labeled_dataset.csv", help="Path to labeled CSV")
    parser.add_argument("--epochs", type=int, default=4, help="Training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    args = parser.parse_args()
    main(args)

"""
TakeMeter Zero-Shot Baseline
Classifies NBA takes using Groq llama-3.3-70b-versatile with no fine-tuning.

Usage:
    export GROQ_API_KEY=your_key_here
    python src/baseline.py
    python src/baseline.py --data data/labeled_dataset.csv
"""

import argparse
import json
import os
import time

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from groq import Groq

LABEL2ID = {"analysis": 0, "hot_take": 1, "reaction": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# ── Prompt (label definitions copied verbatim from planning.md) ────────────────
SYSTEM_PROMPT = """You are a classifier that categorizes NBA Reddit posts into exactly one of three labels.

Label definitions:

1. analysis — The post makes a structured argument backed by statistics, historical comparison, or tactical observation. Evidence is specific and verifiable. The post explains WHY something is true, not just THAT it is. Removing the evidence would weaken the claim.

2. hot_take — A bold, confident opinion stated without supporting evidence. The claim may be true or false, but the post asserts rather than argues. Statistics may be mentioned but are decorative, not argumentative. The claim would survive intact even if you removed the evidence.

3. reaction — An immediate emotional response to a specific event. Little to no argument — the post expresses excitement, frustration, disbelief, or joy about something that just happened. It fails the three-day test: it would not make sense posted three days after the event.

Decision rules:
- If removing the evidence weakens the claim → analysis
- If the claim survives evidence removal → hot_take
- If the post only makes sense as a response to a just-occurred event → reaction

Output ONLY the label name: analysis, hot_take, or reaction
No explanation. No punctuation. No extra words. Just the label."""


def classify(client: Groq, text: str, model: str = "llama-3.3-70b-versatile") -> tuple[str, bool]:
    """Returns (label, is_parseable)."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Classify this NBA post:\n\n{text}"},
            ],
            max_tokens=10,
            temperature=0.0,
        )
        raw = response.choices[0].message.content.strip().lower()
        for label in LABEL2ID:
            if label in raw:
                return label, True
        return "UNPARSEABLE", False
    except Exception as e:
        print(f"  API error: {e}")
        return "UNPARSEABLE", False


def load_test_split(csv_path: str):
    """Reproduce the exact same test split as finetune.py (same seed + strategy)."""
    df = pd.read_csv(csv_path)[["text", "label"]].dropna()
    df["label_id"] = df["label"].map(LABEL2ID)
    df = df.dropna(subset=["label_id"]).copy()
    df["label_id"] = df["label_id"].astype(int)
    _, temp_df = train_test_split(df, test_size=0.30, random_state=42, stratify=df["label_id"])
    _, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df["label_id"])
    return test_df.reset_index(drop=True)


def main(args):
    os.makedirs("outputs", exist_ok=True)

    api_key = os.environ.get("GROQ_API_KEY") or args.api_key
    if not api_key:
        raise ValueError(
            "Groq API key required. Set GROQ_API_KEY env var or pass --api-key."
        )

    client = Groq(api_key=api_key)
    test_df = load_test_split(args.data)
    label_names = [ID2LABEL[i] for i in range(3)]

    print(f"Running zero-shot baseline on {len(test_df)} test examples...")
    print(f"Model: llama-3.3-70b-versatile\n")

    predictions = []
    unparseable_count = 0
    for i, row in test_df.iterrows():
        pred, parseable = classify(client, row["text"])
        if not parseable:
            unparseable_count += 1
            pred = "hot_take"  # fallback to modal class
            print(f"  [WARN] Unparseable at index {i}: falling back to hot_take")
        predictions.append(pred)
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(test_df)} classified...")
        time.sleep(0.15)  # conservative rate limit buffer

    unparseable_rate = unparseable_count / len(test_df)
    print(f"\nUnparseable responses: {unparseable_count}/{len(test_df)} "
          f"({unparseable_rate*100:.1f}%)")

    true_labels = test_df["label_id"].tolist()
    pred_ids = [LABEL2ID.get(p, 1) for p in predictions]

    acc = accuracy_score(true_labels, pred_ids)
    report = classification_report(
        true_labels, pred_ids, target_names=label_names, output_dict=True
    )
    cm = confusion_matrix(true_labels, pred_ids).tolist()

    print(f"\nBaseline Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    print("\nClassification Report:")
    print(classification_report(true_labels, pred_ids, target_names=label_names))
    print("\nConfusion Matrix (rows=true, cols=predicted):")
    print(f"{'':>18}", " ".join(f"{l:>12}" for l in label_names))
    for i, row in enumerate(cm):
        print(f"  true:{label_names[i]:>10}", " ".join(f"{v:>12}" for v in row))

    results_block = {
        "baseline": {
            "model": "llama-3.3-70b-versatile (zero-shot)",
            "prompt_strategy": "system prompt with label definitions + decision rules",
            "accuracy": float(acc),
            "unparseable_rate": float(unparseable_rate),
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
    print(f"\nBaseline results saved to {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Zero-shot LLM baseline for TakeMeter")
    parser.add_argument("--data", default="data/labeled_dataset.csv")
    parser.add_argument("--api-key", default="", help="Groq API key (or set GROQ_API_KEY env var)")
    args = parser.parse_args()
    main(args)

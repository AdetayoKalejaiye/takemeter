"""
TakeMeter Evaluation Reporter
Prints a formatted comparison of baseline vs fine-tuned model performance.

Usage:
    python src/evaluate.py
    python src/evaluate.py --results outputs/evaluation_results.json
"""

import argparse
import json
import os


def fmt(v, pct=False):
    if pct:
        return f"{v*100:.1f}%"
    return f"{v:.3f}"


def print_table(headers, rows, indent=2):
    col_widths = [
        max(len(str(headers[i])), max((len(str(r[i])) for r in rows), default=0))
        for i in range(len(headers))
    ]
    pad = " " * indent
    divider = pad + "-+-".join("-" * w for w in col_widths)
    row_fmt = pad + " | ".join(f"{{:<{w}}}" for w in col_widths)
    print(row_fmt.format(*[str(h) for h in headers]))
    print(divider)
    for row in rows:
        print(row_fmt.format(*[str(c) for c in row]))


def report_model(name: str, data: dict):
    label_names = list(data["per_class"].keys())
    print(f"\n{'='*62}")
    print(f"  {name.upper()}")
    print(f"{'='*62}")
    print(f"  Overall Accuracy : {fmt(data['accuracy'], pct=True)}")
    if "unparseable_rate" in data:
        print(f"  Unparseable Rate : {fmt(data['unparseable_rate'], pct=True)}")
    print()
    headers = ["Label", "Precision", "Recall", "F1-Score", "Support"]
    rows = [
        [
            lbl,
            fmt(data["per_class"][lbl]["precision"]),
            fmt(data["per_class"][lbl]["recall"]),
            fmt(data["per_class"][lbl]["f1"]),
            str(data["per_class"][lbl]["support"]),
        ]
        for lbl in label_names
    ]
    print_table(headers, rows)

    if "confusion_matrix" in data:
        cm = data["confusion_matrix"]
        print("\n  Confusion Matrix (rows = true label, cols = predicted):")
        header = ["True \\ Pred"] + [f"pred:{l}" for l in label_names]
        cm_rows = [
            [f"true:{label_names[i]}"] + [str(cm[i][j]) for j in range(len(label_names))]
            for i in range(len(label_names))
        ]
        print_table(header, cm_rows)


def main(args):
    if not os.path.exists(args.results):
        print(f"Results file not found: {args.results}")
        print("Run baseline.py and finetune.py first.")
        return

    with open(args.results) as f:
        results = json.load(f)

    print("\n" + "=" * 62)
    print("  TAKEMETER — FULL EVALUATION REPORT")
    print("  Dataset: r/nba discourse quality  |  Labels: 3")
    print("=" * 62)

    if "baseline" in results:
        report_model("Baseline: " + results["baseline"].get("model", "zero-shot LLM"), results["baseline"])

    if "finetuned" in results:
        report_model("Fine-tuned: " + results["finetuned"].get("model", "distilbert"), results["finetuned"])

    if "baseline" in results and "finetuned" in results:
        b_acc = results["baseline"]["accuracy"]
        ft_acc = results["finetuned"]["accuracy"]
        gain = (ft_acc - b_acc) * 100
        print(f"\n{'='*62}")
        print(f"  COMPARISON SUMMARY")
        print(f"{'='*62}")
        print(f"  Baseline accuracy  : {fmt(b_acc, pct=True)}")
        print(f"  Fine-tuned accuracy: {fmt(ft_acc, pct=True)}")
        print(f"  Improvement        : +{gain:.1f} percentage points")
        if gain >= 15:
            print(f"  ✓ Meets success criterion (≥ +15 pp improvement)")
        else:
            print(f"  ✗ Below success criterion (≥ +15 pp improvement)")
        label_names = list(results["finetuned"]["per_class"].keys())
        all_above_threshold = all(
            results["finetuned"]["per_class"][l]["f1"] >= 0.72
            for l in label_names
        )
        min_f1 = min(results["finetuned"]["per_class"][l]["f1"] for l in label_names)
        print(f"  Min per-class F1   : {min_f1:.3f}", end="")
        print(f" ({'✓' if all_above_threshold else '✗'} all ≥ 0.72 target)")
        print("=" * 62 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="outputs/evaluation_results.json")
    args = parser.parse_args()
    main(args)

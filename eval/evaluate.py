"""Entity-level precision/recall/F1 evaluation for PrivacyShield."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalize_span(span: dict) -> tuple[int, int, str]:
    label = span.get("label", span.get("type"))
    return int(span["start"]), int(span["end"]), str(label)


def score_entities(gold_examples: list[dict], predicted_examples: list[list[dict]]) -> dict[str, dict[str, float]]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for example, predictions in zip(gold_examples, predicted_examples, strict=True):
        gold = {normalize_span(span) for span in example.get("spans", [])}
        pred = {normalize_span(span) for span in predictions}

        for _, _, label in gold | pred:
            counts[label]
        for span in pred & gold:
            counts[span[2]]["tp"] += 1
        for span in pred - gold:
            counts[span[2]]["fp"] += 1
        for span in gold - pred:
            counts[span[2]]["fn"] += 1

    totals = {"tp": 0, "fp": 0, "fn": 0}
    metrics: dict[str, dict[str, float]] = {}
    for label, values in sorted(counts.items()):
        totals["tp"] += values["tp"]
        totals["fp"] += values["fp"]
        totals["fn"] += values["fn"]
        metrics[label] = _metrics(values)
    metrics["OVERALL"] = _metrics(totals)
    return metrics


def _metrics(values: dict[str, int]) -> dict[str, float]:
    tp, fp, fn = values["tp"], values["fp"], values["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def markdown_table(method_rows: dict[str, dict[str, dict[str, float]]]) -> str:
    labels = sorted({label for metrics in method_rows.values() for label in metrics if label != "OVERALL"})
    preferred = [label for label in ["PERSON", "ADDRESS", "ORG", "AWS_KEY", "JWT", "SECRET"] if label in labels]
    remaining = [label for label in labels if label not in preferred]
    columns = preferred + remaining + ["OVERALL"]

    header = "| Method | " + " | ".join(f"{label} recall" for label in columns) + " | Overall F1 |"
    sep = "|---" * (len(columns) + 2) + "|"
    rows = [header, sep]
    for method, metrics in method_rows.items():
        values = [f"{metrics.get(label, {}).get('recall', 0.0):.2f}" for label in columns]
        rows.append(f"| {method} | " + " | ".join(values) + f" | {metrics['OVERALL']['f1']:.2f} |")
    return "\n".join(rows)


def run_regex_baseline(examples: list[dict]) -> list[list[dict]]:
    from detectors import detect

    return [detect(example["text"]) for example in examples]


def evaluate_file(path: str | Path) -> dict[str, dict[str, dict[str, float]]]:
    examples = load_jsonl(path)
    return {"regex-only": score_entities(examples, run_regex_baseline(examples))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="data/eval/test.jsonl")
    parser.add_argument("--report", default="eval/report.md")
    args = parser.parse_args()

    rows = evaluate_file(args.dataset)
    report = "# PrivacyShield Evaluation\n\n" + markdown_table(rows) + "\n"
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

"""Build reproducible synthetic train/val/test and Indian OOD eval sets."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import generate_synth


SEED = 42


def _write_jsonl(path: Path, examples: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")


def _make_synth(n: int) -> list[dict]:
    return [generate_synth.make_example(generate_synth.rng.choice(generate_synth._TEMPLATES)) for _ in range(n)]


def _ood_examples() -> list[dict]:
    templates = [
        "Support escalation: {PERSON}, Aadhaar {AADHAAR}, UPI {UPI}, says card {CARD} failed at checkout.",
        "Internal note from {ORG}: rotate AWS credential {AWS_KEY}; notify owner at {EMAIL}.",
        "Courier label: {PERSON}, {ADDRESS}; call {PHONE} before delivery.",
        "Leaked env file has JWT={JWT} and backup secret {SECRET}.",
    ]
    return [generate_synth.make_example(template) for template in templates]


def build(n_synth: int, out_dir: str | Path = "data/eval") -> dict[str, Path]:
    examples = _make_synth(n_synth)
    random.Random(SEED).shuffle(examples)

    train_end = int(n_synth * 0.8)
    val_end = int(n_synth * 0.9)
    splits = {
        "train": examples[:train_end],
        "val": examples[train_end:val_end],
        "test": examples[val_end:],
        "ood": _ood_examples(),
    }

    out = Path(out_dir)
    paths: dict[str, Path] = {}
    for name, rows in splits.items():
        path = out / f"{name}.jsonl"
        _write_jsonl(path, rows)
        paths[name] = path
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-synth", type=int, default=8000)
    parser.add_argument("--out-dir", default="data/eval")
    args = parser.parse_args()

    paths = build(args.n_synth, args.out_dir)
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()

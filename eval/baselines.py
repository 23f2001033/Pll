"""Baselines for PrivacyShield evaluation."""
from __future__ import annotations

from detectors import detect


def regex_only(text: str) -> list[dict]:
    return detect(text)


def base_model_ner(text: str) -> list[dict]:
    """Graceful placeholder for an unfine-tuned base model baseline."""
    try:
        from transformers.utils import is_torch_available

        if not is_torch_available():
            return []
    except Exception:
        return []
    return []


def predict_examples(examples: list[dict], method: str = "regex-only") -> list[list[dict]]:
    if method == "regex-only":
        return [regex_only(example["text"]) for example in examples]
    if method == "base-model":
        return [base_model_ner(example["text"]) for example in examples]
    raise ValueError(f"unknown baseline: {method}")

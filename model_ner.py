"""Optional Hugging Face token-classifier layer for contextual PII."""
from __future__ import annotations

import os
from functools import lru_cache


DEFAULT_MODEL_ID = os.getenv("PRIVACYSHIELD_NER_MODEL", "your-hf-username/privacyshield-ner")


def model_ready() -> bool:
    if DEFAULT_MODEL_ID.startswith("your-hf-username/"):
        return False
    try:
        from transformers.utils import is_torch_available

        return is_torch_available()
    except Exception:
        return False


@lru_cache(maxsize=1)
def _pipeline():
    from transformers import pipeline
    from transformers.utils import is_torch_available

    if not is_torch_available():
        raise RuntimeError("PyTorch is not available; running rules-only mode")
    return pipeline(
        "token-classification",
        model=DEFAULT_MODEL_ID,
        tokenizer=DEFAULT_MODEL_ID,
        aggregation_strategy="simple",
    )


def detect_entities(text: str) -> list[dict]:
    if not model_ready():
        return []
    try:
        entities = _pipeline()(text)
    except Exception:
        return []

    findings: list[dict] = []
    for entity in entities:
        label = str(entity.get("entity_group", entity.get("entity", ""))).replace("B-", "").replace("I-", "")
        if label not in {"PERSON", "ADDRESS", "ORG"}:
            continue
        start = int(entity["start"])
        end = int(entity["end"])
        findings.append(
            {
                "start": start,
                "end": end,
                "type": label,
                "value": text[start:end],
                "source": "model",
                "confidence": float(entity.get("score", 0.0)),
            }
        )
    return findings

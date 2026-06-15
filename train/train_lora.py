"""Colab-oriented LoRA fine-tune script for PrivacyShield contextual NER."""
from __future__ import annotations

import argparse
from dataclasses import dataclass

from datasets import Dataset, load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)


LABELS = ["O", "B-PERSON", "I-PERSON", "B-ADDRESS", "I-ADDRESS", "B-ORG", "I-ORG"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}
TARGETS = {"PERSON", "ADDRESS", "ORG"}


@dataclass
class SpanExample:
    text: str
    spans: list[dict]


def load_ai4privacy_subset(limit: int) -> list[SpanExample]:
    dataset = load_dataset("ai4privacy/pii-masking-300k", split=f"train[:{limit}]")
    examples: list[SpanExample] = []
    for row in dataset:
        text = row.get("source_text") or row.get("text") or ""
        raw_spans = row.get("privacy_mask") or row.get("spans") or []
        spans = []
        for span in raw_spans:
            label = str(span.get("label", span.get("entity_type", ""))).upper()
            mapped = "PERSON" if "NAME" in label or "PERSON" in label else None
            mapped = "ADDRESS" if "ADDRESS" in label else mapped
            mapped = "ORG" if "ORG" in label or "COMPANY" in label else mapped
            if mapped in TARGETS and "start" in span and "end" in span:
                spans.append({"start": int(span["start"]), "end": int(span["end"]), "label": mapped})
        if text:
            examples.append(SpanExample(text=text, spans=spans))
    return examples


def to_dataset(examples: list[SpanExample]) -> Dataset:
    return Dataset.from_dict({"text": [ex.text for ex in examples], "spans": [ex.spans for ex in examples]})


def align_labels(batch, tokenizer):
    tokenized = tokenizer(batch["text"], truncation=True, offsets_mapping=True)
    all_labels = []
    for offsets, spans in zip(tokenized["offset_mapping"], batch["spans"], strict=True):
        labels = [LABEL_TO_ID["O"]] * len(offsets)
        for span in spans:
            label = span["label"]
            if label not in TARGETS:
                continue
            first = True
            for i, (start, end) in enumerate(offsets):
                if start == end:
                    labels[i] = -100
                    continue
                if start < span["end"] and end > span["start"]:
                    prefix = "B" if first else "I"
                    labels[i] = LABEL_TO_ID[f"{prefix}-{label}"]
                    first = False
        all_labels.append(labels)
    tokenized.pop("offset_mapping")
    tokenized["labels"] = all_labels
    return tokenized


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="xlm-roberta-base")
    parser.add_argument("--hub-model-id", required=True)
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model,
        num_labels=len(LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )
    model = get_peft_model(
        model,
        LoraConfig(task_type=TaskType.TOKEN_CLS, r=8, lora_alpha=16, lora_dropout=0.05),
    )

    examples = load_ai4privacy_subset(args.limit)
    dataset = to_dataset(examples).train_test_split(test_size=0.1, seed=args.seed)
    tokenized = dataset.map(lambda batch: align_labels(batch, tokenizer), batched=True, remove_columns=["text", "spans"])

    training_args = TrainingArguments(
        output_dir="privacyshield-ner-output",
        learning_rate=2e-4,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=args.epochs,
        fp16=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=25,
        push_to_hub=True,
        hub_model_id=args.hub_model_id,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
    )
    trainer.train()
    trainer.push_to_hub()


if __name__ == "__main__":
    main()

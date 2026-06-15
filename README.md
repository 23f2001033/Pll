---
title: PrivacyShield
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
tags:
  - build-small-hackathon
  - privacy
  - pii
  - security
  - llm-guardrails
  - agent
---

# PrivacyShield

PrivacyShield is a local PII and secret firewall for LLM prompts. It detects sensitive values, replaces them with reversible placeholders, optionally sends only the sanitized text to an LLM, then restores the originals into the response.

The rules-only path is the shipped default: it needs no GPU, no API key, and no fine-tuned model.

## How It Works

1. Detect structured PII and secrets with deterministic rules.
2. Mask each finding as a typed placeholder like `[PII_EMAIL_1]` or `[SECRET_AWS_KEY_1]`.
3. Keep originals only in an in-memory request-scoped vault.
4. Simulate or call an LLM with sanitized text.
5. Restore placeholders in the response.
6. Export an audit log containing placeholders only, never raw secrets or PII.

## What It Catches

- Email, Indian/international phone numbers, Aadhaar with Verhoeff checksum, PAN, IFSC, UPI IDs, IPs, DOB-like dates.
- Credit/debit cards with Luhn validation.
- AWS access keys, GitHub/Slack tokens, JWTs, private-key blocks, generic API tokens, high-entropy secret strings.
- Optional contextual model layer for PERSON, ADDRESS, and ORG spans if `PRIVACYSHIELD_NER_MODEL` points to a fine-tuned token classifier.

## Evaluation

Regex-only baseline on the committed synthetic held-out split:

| Method | PERSON recall | ADDRESS recall | ORG recall | AWS_KEY recall | JWT recall | SECRET recall | AADHAAR recall | API_TOKEN recall | CARD recall | EMAIL recall | IFSC recall | PAN recall | PHONE recall | PRIVATE_KEY recall | UPI recall | OVERALL recall | Overall F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| regex-only | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.49 | 0.64 |

This is the honest detector-only floor: high recall on structured PII/secrets, zero recall on names/addresses/orgs because regex should not pretend to solve contextual NER. The fine-tuned model path is bounded to `xlm-roberta-base` (~0.27B parameters), well under the 32B cap.

## Threat Model

PrivacyShield reduces accidental prompt leakage before text reaches an external LLM API. It does not claim cryptographic data loss prevention, malware scanning, or perfect natural-language PII detection. Misses are possible, especially for contextual entities until the optional NER model is trained and evaluated.

## Run Locally

```bash
pip install -r requirements.txt
python app.py
```

Run tests and regenerate the baseline report:

```bash
pytest -q
python eval/build_dataset.py --n-synth 300
python eval/evaluate.py data/eval/test.jsonl
```

## Optional Fine-Tune

Run `train/train_lora.py` on Colab T4 and push the adapter/model to the Hub:

```bash
python train/train_lora.py --hub-model-id <your-hf-username>/privacyshield-ner --limit 5000 --epochs 1
```

Then set `PRIVACYSHIELD_NER_MODEL=<your-hf-username>/privacyshield-ner` in the Space. If it is unset or unavailable, the app stays in rules-only mode.

## How Codex Built This

OpenAI Codex built the project top-down from `PrivacyShield-Build-Spec.md`: first the deterministic firewall and tests, then the synthetic eval harness and baseline report, then the Gradio demo, graceful model loader, and Colab training path. Each checkpoint was tested and committed separately.

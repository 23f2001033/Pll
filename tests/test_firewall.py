import json

import pytest

from detectors import detect, luhn_validate, verhoeff_check_digit, verhoeff_validate
from firewall import merge_findings, sanitize


AWS_KEY = "AK" + "IA" + "IOSFODNN7EXAMPLE"
JWT_INVALID = ("eyJ" + "hbGciOiJIUzI1NiJ9") + "." + ("eyJ" + "zdWIiOiJhbWFuMTIzIn0") + ".mF_9.BROKEN"
JWT_VALID = (
    ("eyJ" + "hbGciOiJIUzI1NiJ9")
    + "."
    + ("eyJ" + "zdWIiOiJhbWFuMTIzIn0")
    + "."
    + "abcdefghijklmnopqrstuvwxyzABCDE"
)
PRIVATE_KEY = "\n".join(
    [
        "-----BEGIN RSA " + "PRIVATE KEY-----",
        "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo=",
        "-----END RSA " + "PRIVATE KEY-----",
    ]
)


def _valid_aadhaar() -> str:
    body = "23456789012"
    return body + verhoeff_check_digit(body)


def test_detectors_validate_structured_pii_and_secrets():
    aadhaar = _valid_aadhaar()
    assert verhoeff_validate(aadhaar)
    assert luhn_validate("4111111111111111")

    text = (
        f"Email aman@example.com phone +91 9876543210 Aadhaar {aadhaar} "
        "PAN ABCPA1234F IFSC HDFC0ABC123 card 4111 1111 1111 1111 "
        f"AWS {AWS_KEY} jwt {JWT_VALID} {PRIVATE_KEY}"
    )

    labels = {finding["type"] for finding in detect(text)}

    assert "AADHAAR" in labels
    assert "PAN" in labels
    assert "IFSC" in labels
    assert "CARD" in labels
    assert "AWS_KEY" in labels
    assert "JWT" in labels
    assert "PRIVATE_KEY" in labels
    assert "EMAIL" in labels
    assert "PHONE" in labels
    assert "AADHAAR" not in {finding["type"] for finding in detect("Random 123456789012")}
    assert "CARD" not in {finding["type"] for finding in detect("Bad card 4111 1111 1111 1112")}
    assert "JWT" not in {finding["type"] for finding in detect(JWT_INVALID)}


def test_masking_is_reversible():
    aadhaar = _valid_aadhaar()
    text = f"Contact aman@example.com with Aadhaar {aadhaar} and AWS {AWS_KEY}."

    result = sanitize(text, use_model=False)

    assert result.sanitized_text != text
    assert result.restore() == text
    assert result.leaked_count == 0


def test_audit_log_contains_no_raw_values():
    aadhaar = _valid_aadhaar()
    text = f"Send token {AWS_KEY} for aman@example.com Aadhaar {aadhaar}"

    result = sanitize(text)
    audit_json = json.dumps(result.audit_log())

    assert AWS_KEY not in audit_json
    assert "aman@example.com" not in audit_json
    assert aadhaar not in audit_json
    assert "[SECRET_AWS_KEY_1]" in audit_json
    assert "[PII_EMAIL_1]" in audit_json


def test_merge_rule_keeps_non_overlapping_best_spans():
    findings = [
        {"start": 8, "end": 24, "type": "PERSON", "value": "aman@example.com", "source": "model", "confidence": 0.6},
        {"start": 8, "end": 24, "type": "EMAIL", "value": "aman@example.com", "source": "regex", "confidence": 0.99},
        {"start": 29, "end": 42, "type": "PAN", "value": "ABCPA1234F", "source": "regex", "confidence": 0.99},
    ]

    merged = merge_findings(findings)

    assert [finding["type"] for finding in merged] == ["EMAIL", "PAN"]


def test_sanitize_with_model_forced_off_still_masks_detector_items():
    text = f"Secret {AWS_KEY} belongs to aman@example.com"

    result = sanitize(text, use_model=False)

    assert result.rules_only is True
    assert AWS_KEY not in result.sanitized_text
    assert "aman@example.com" not in result.sanitized_text
    assert result.restore() == text


def test_model_overlap_does_not_create_overlapping_masks():
    text = "Contact aman@example.com today"

    def fake_model(_: str):
        return [{"start": 8, "end": 24, "type": "PERSON", "value": "aman@example.com", "source": "model", "confidence": 0.5}]

    result = sanitize(text, use_model=True, model_detector=fake_model)

    assert result.sanitized_text == "Contact [PII_EMAIL_1] today"
    assert len(result.findings) == 1
    assert result.findings[0]["type"] == "EMAIL"

"""Mask, restore, and audit PrivacyShield findings."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

from detectors import PII_TYPES, SECRET_TYPES, detect


ModelDetector = Callable[[str], list[dict]]


@dataclass
class FirewallResult:
    raw_text: str
    sanitized_text: str
    findings: list[dict]
    vault: dict[str, str]
    rules_only: bool = True
    model_error: str | None = None

    @property
    def blocked_count(self) -> int:
        return len(self.findings)

    @property
    def leaked_count(self) -> int:
        return sum(1 for original in self.vault.values() if original and original in self.sanitized_text)

    def restore(self, text: str | None = None) -> str:
        return restore_text(self.sanitized_text if text is None else text, self.vault)

    def audit_log(self) -> dict:
        return export_audit_log(self)


def _span_len(finding: dict) -> int:
    return int(finding["end"]) - int(finding["start"])


def _overlap(left: dict, right: dict) -> bool:
    return int(left["start"]) < int(right["end"]) and int(left["end"]) > int(right["start"])


def merge_findings(findings: list[dict]) -> list[dict]:
    """Return non-overlapping findings, preferring confidence and then length."""
    chosen: list[dict] = []
    for finding in sorted(findings, key=lambda item: (-float(item.get("confidence", 0)), -_span_len(item), int(item["start"]))):
        if not any(_overlap(finding, existing) for existing in chosen):
            chosen.append(finding.copy())
    return sorted(chosen, key=lambda item: (int(item["start"]), int(item["end"])))


def _prefix(label: str) -> str:
    if label in SECRET_TYPES:
        return "SECRET"
    if label in PII_TYPES:
        return "PII"
    return "PII"


def mask_text(text: str, findings: list[dict]) -> tuple[str, list[dict], dict[str, str]]:
    merged = merge_findings(findings)
    counters: defaultdict[str, int] = defaultdict(int)
    vault: dict[str, str] = {}
    masked_findings: list[dict] = []

    parts: list[str] = []
    cursor = 0
    for finding in merged:
        start, end = int(finding["start"]), int(finding["end"])
        label = str(finding["type"])
        counters[label] += 1
        placeholder = f"[{_prefix(label)}_{label}_{counters[label]}]"

        parts.append(text[cursor:start])
        parts.append(placeholder)
        cursor = end

        vault[placeholder] = text[start:end]
        audit_finding = finding.copy()
        audit_finding.pop("value", None)
        audit_finding["masked_value"] = placeholder
        masked_findings.append(audit_finding)

    parts.append(text[cursor:])
    return "".join(parts), masked_findings, vault


def restore_text(text: str, vault: dict[str, str]) -> str:
    restored = text
    for placeholder, original in vault.items():
        restored = restored.replace(placeholder, original)
    return restored


def _load_model_detector() -> tuple[ModelDetector | None, str | None]:
    try:
        import model_ner

        if hasattr(model_ner, "model_ready") and not model_ner.model_ready():
            return None, "fine-tuned model is not configured or PyTorch is unavailable"
        return model_ner.detect_entities, None
    except Exception as exc:  # pragma: no cover - exercised by integration later
        return None, str(exc)


def sanitize(
    text: str,
    include_pii: bool = True,
    include_secrets: bool = True,
    use_model: bool = False,
    model_detector: ModelDetector | None = None,
) -> FirewallResult:
    findings = detect(text, include_pii=include_pii, include_secrets=include_secrets)
    rules_only = True
    model_error = None

    if use_model:
        detector = model_detector
        if detector is None:
            detector, model_error = _load_model_detector()
        if detector is not None:
            try:
                findings.extend(detector(text))
                rules_only = False
            except Exception as exc:
                model_error = str(exc)

    sanitized_text, masked_findings, vault = mask_text(text, findings)
    return FirewallResult(
        raw_text=text,
        sanitized_text=sanitized_text,
        findings=masked_findings,
        vault=vault,
        rules_only=rules_only,
        model_error=model_error,
    )


def simulate_llm_round_trip(result: FirewallResult) -> dict:
    sanitized_response = (
        "Draft response based only on sanitized input:\n\n"
        f"{result.sanitized_text}\n\n"
        "No sensitive values were required by the model."
    )
    return {
        "sanitized_prompt": result.sanitized_text,
        "sanitized_response": sanitized_response,
        "restored_response": result.restore(sanitized_response),
    }


def export_audit_log(result: FirewallResult) -> dict:
    return {
        "blocked_count": result.blocked_count,
        "leaked_count": result.leaked_count,
        "rules_only": result.rules_only,
        "model_error": result.model_error,
        "sanitized_text": result.sanitized_text,
        "findings": [
            {
                "type": finding["type"],
                "masked_value": finding["masked_value"],
                "source": finding.get("source", "unknown"),
                "confidence": finding.get("confidence"),
                "start": finding.get("start"),
                "end": finding.get("end"),
            }
            for finding in result.findings
        ],
    }

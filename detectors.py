"""Deterministic PII and secret detectors for PrivacyShield."""
from __future__ import annotations

import math
import re
from collections.abc import Iterable


PII_TYPES = {
    "EMAIL",
    "PHONE",
    "AADHAAR",
    "PAN",
    "IFSC",
    "CARD",
    "IP",
    "DOB",
    "UPI",
    "PERSON",
    "ADDRESS",
    "ORG",
}
SECRET_TYPES = {
    "AWS_KEY",
    "GITHUB_TOKEN",
    "SLACK_TOKEN",
    "JWT",
    "PRIVATE_KEY",
    "API_TOKEN",
    "SECRET",
}


# ---- Verhoeff (Aadhaar) ----------------------------------------------------
_D = [
    [0,1,2,3,4,5,6,7,8,9],[1,2,3,4,0,6,7,8,9,5],[2,3,4,0,1,7,8,9,5,6],
    [3,4,0,1,2,8,9,5,6,7],[4,0,1,2,3,9,5,6,7,8],[5,9,8,7,6,0,4,3,2,1],
    [6,5,9,8,7,1,0,4,3,2],[7,6,5,9,8,2,1,0,4,3],[8,7,6,5,9,3,2,1,0,4],
    [9,8,7,6,5,4,3,2,1,0]]
_P = [
    [0,1,2,3,4,5,6,7,8,9],[1,5,7,6,2,8,3,0,9,4],[5,8,0,3,7,9,6,1,4,2],
    [8,9,1,6,0,4,3,5,2,7],[9,4,5,3,1,2,6,8,7,0],[4,2,8,6,5,7,3,9,0,1],
    [2,7,9,3,8,0,6,4,1,5],[7,0,4,6,9,1,3,2,5,8]]
_INV = [0,4,3,2,1,5,6,7,8,9]

def verhoeff_check_digit(number: str) -> str:
    c = 0
    for i, item in enumerate(reversed(number)):
        c = _D[c][_P[(i + 1) % 8][int(item)]]
    return str(_INV[c])

def verhoeff_validate(number: str) -> bool:
    c = 0
    for i, item in enumerate(reversed(number)):
        c = _D[c][_P[i % 8][int(item)]]
    return c == 0


# ---- Luhn (cards) ----------------------------------------------------------
def luhn_check_digit(payload: str) -> str:
    s = 0
    for i, ch in enumerate(reversed(payload)):  # payload rightmost is doubled (check digit will sit at pos 0)
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            if d > 9: d -= 9
        s += d
    return str((10 - (s % 10)) % 10)

def luhn_validate(card: str) -> bool:
    s = 0
    for i, ch in enumerate(reversed(card)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9: d -= 9
        s += d
    return s % 10 == 0


def _finding(start: int, end: int, label: str, value: str, source: str = "regex", confidence: float = 0.99) -> dict:
    return {
        "start": start,
        "end": end,
        "type": label,
        "value": value,
        "source": source,
        "confidence": confidence,
    }


def _add_regex_findings(
    findings: list[dict],
    text: str,
    pattern: str,
    label: str,
    flags: int = 0,
    confidence: float = 0.99,
) -> None:
    for match in re.finditer(pattern, text, flags):
        group = "value" if "value" in match.groupdict() else 0
        start, end = match.span(group)
        findings.append(_finding(start, end, label, match.group(group), confidence=confidence))


def _digits(value: str) -> str:
    return re.sub(r"\D", "", value)


def _shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    counts = {ch: value.count(ch) for ch in set(value)}
    return -sum((count / len(value)) * math.log2(count / len(value)) for count in counts.values())


def _looks_like_dictionary_word(value: str) -> bool:
    alpha = re.sub(r"[^A-Za-z]", "", value)
    return len(alpha) == len(value) and value.isalpha()


def _has_secret_mix(value: str) -> bool:
    classes = [
        any(ch.islower() for ch in value),
        any(ch.isupper() for ch in value),
        any(ch.isdigit() for ch in value),
        any(not ch.isalnum() for ch in value),
    ]
    return sum(classes) >= 2


def _overlaps_any(start: int, end: int, spans: Iterable[dict]) -> bool:
    return any(start < span["end"] and end > span["start"] for span in spans)


def detect_pii(text: str) -> list[dict]:
    findings: list[dict] = []

    _add_regex_findings(findings, text, r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "EMAIL", re.I)
    _add_regex_findings(findings, text, r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)", "PHONE")
    _add_regex_findings(findings, text, r"\b[A-Z]{3}[PCHABGJLFT][A-Z]\d{4}[A-Z]\b", "PAN")
    _add_regex_findings(findings, text, r"\b[A-Z]{4}0[A-Z0-9]{6}\b", "IFSC")
    _add_regex_findings(findings, text, r"\b[\w.-]{2,}@(okhdfcbank|oksbi|okicici|ybl|paytm|upi|[A-Za-z0-9]*(?:bank|sbi|icici))\b", "UPI", re.I)
    _add_regex_findings(
        findings,
        text,
        r"\b(?:DOB[:\s]*)?(?:[0-3]?\d[/-][01]?\d[/-](?:19|20)\d{2}|(?:19|20)\d{2}[/-][01]?\d[/-][0-3]?\d)\b",
        "DOB",
        re.I,
        confidence=0.85,
    )

    for match in re.finditer(r"(?<!\d)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\d)", text):
        normalized = _digits(match.group(0))
        if len(normalized) == 12 and verhoeff_validate(normalized):
            findings.append(_finding(match.start(), match.end(), "AADHAAR", match.group(0)))

    for match in re.finditer(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)", text):
        normalized = _digits(match.group(0))
        if 13 <= len(normalized) <= 19 and luhn_validate(normalized):
            findings.append(_finding(match.start(), match.end(), "CARD", match.group(0)))

    for match in re.finditer(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", text):
        parts = match.group(0).split(".")
        if all(0 <= int(part) <= 255 for part in parts):
            findings.append(_finding(match.start(), match.end(), "IP", match.group(0)))

    return findings


def detect_secrets(text: str) -> list[dict]:
    findings: list[dict] = []

    _add_regex_findings(findings, text, r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b", "AWS_KEY")
    _add_regex_findings(findings, text, r"\bgh[pousr]_[A-Za-z0-9_]{36,255}\b", "GITHUB_TOKEN")
    _add_regex_findings(findings, text, r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b", "SLACK_TOKEN")
    _add_regex_findings(findings, text, r"\b[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{20,}\b", "JWT")
    _add_regex_findings(
        findings,
        text,
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        "PRIVATE_KEY",
        flags=re.S,
    )
    _add_regex_findings(
        findings,
        text,
        r"(?i)\b(?:api[_-]?key|api[_-]?secret|token|secret|password)\s*[:=]\s*['\"]?(?P<value>[A-Za-z0-9_./+=-]{16,})['\"]?",
        "API_TOKEN",
        confidence=0.9,
    )

    protected = findings[:]
    for match in re.finditer(r"\b[A-Za-z0-9+/=_-]{20,}\b", text):
        value = match.group(0)
        if _overlaps_any(match.start(), match.end(), protected):
            continue
        if _looks_like_dictionary_word(value) or not _has_secret_mix(value):
            continue
        if _shannon_entropy(value) >= 4.0:
            findings.append(_finding(match.start(), match.end(), "SECRET", value, source="entropy", confidence=0.75))

    return findings


def detect(text: str, include_pii: bool = True, include_secrets: bool = True) -> list[dict]:
    findings: list[dict] = []
    if include_pii:
        findings.extend(detect_pii(text))
    if include_secrets:
        findings.extend(detect_secrets(text))
    return sorted(findings, key=lambda item: (item["start"], item["end"]))

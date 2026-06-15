"""PrivacyShield Gradio app."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import gradio as gr

from firewall import FirewallResult, export_audit_log, sanitize, simulate_llm_round_trip


PII_SAMPLE = """Customer Priya Sharma needs help with order PS-1042.
Email: priya.sharma42@gmail.com
Phone: +91 9876543210
Aadhaar: 234567890124
PAN: ABCPA1234F
IFSC: HDFC0ABC123
UPI: priya42@ybl
Please summarize the issue for the support team."""

SECRET_SAMPLE = """# leaked deploy note
AWS_ACCESS_KEY_ID={aws_key}
JWT={jwt}
api_secret={api_token}
{private_key}
Send rollback instructions to aman@example.com."""


def _demo_aws_key() -> str:
    return "AK" + "IA" + "IOSFODNN7EXAMPLE"


def _demo_jwt() -> str:
    return ".".join(
        [
            "eyJ" + "hbGciOiJIUzI1NiJ9",
            "eyJ" + "zdWIiOiJhbWFuMTIzIn0",
            "abcdefghijklmnopqrstuvwxyzABCDE",
        ]
    )


def _demo_private_key() -> str:
    return "\n".join(
        [
            "-----BEGIN RSA " + "PRIVATE KEY-----",
            "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo=",
            "-----END RSA " + "PRIVATE KEY-----",
        ]
    )


def _demo_api_token() -> str:
    return "q8Wz9P1x" + "R5tY2uI7" + "oL0kM3nB" + "6vC9xD2f"


def secret_sample() -> str:
    return SECRET_SAMPLE.format(
        aws_key=_demo_aws_key(),
        jwt=_demo_jwt(),
        api_token=_demo_api_token(),
        private_key=_demo_private_key(),
    )


def _finding_rows(result: FirewallResult) -> list[list[object]]:
    return [
        [
            finding["type"],
            finding["masked_value"],
            finding.get("source", "unknown"),
            round(float(finding.get("confidence") or 0), 3),
        ]
        for finding in result.findings
    ]


def _audit_file(result: FirewallResult | None) -> str | None:
    if result is None:
        return None
    handle = tempfile.NamedTemporaryFile("w", suffix="-privacyshield-audit.json", delete=False, encoding="utf-8")
    with handle:
        json.dump(export_audit_log(result), handle, indent=2)
    return handle.name


def sanitize_ui(text: str, include_pii: bool, include_secrets: bool, use_model: bool):
    result = sanitize(text or "", include_pii=include_pii, include_secrets=include_secrets, use_model=use_model)
    banner = f"{result.blocked_count} items blocked | {result.leaked_count} leaked"
    note = "rules-only mode" if result.rules_only else "rules + fine-tuned model"
    if result.model_error:
        note += f" ({result.model_error})"
    return result.sanitized_text, banner, _finding_rows(result), note, result, _audit_file(result)


def round_trip_ui(result: FirewallResult | None):
    if result is None:
        return "", "", ""
    trip = simulate_llm_round_trip(result)
    return trip["sanitized_prompt"], trip["sanitized_response"], trip["restored_response"]


def build_app() -> gr.Blocks:
    with gr.Blocks(title="PrivacyShield") as demo:
        state = gr.State(None)
        gr.Markdown(
            "# PrivacyShield - your local firewall for LLMs\n"
            "Strip PII & secrets before they ever reach an API. Nothing sensitive leaves your machine."
        )

        with gr.Row():
            pii_btn = gr.Button("Try: PII example")
            secret_btn = gr.Button("Try: leaked-secret example")

        prompt = gr.Textbox(label="Paste a prompt / code snippet", lines=12)
        with gr.Row():
            include_pii = gr.Checkbox(label="PII", value=True)
            include_secrets = gr.Checkbox(label="Secrets", value=True)
            use_model = gr.Checkbox(label="Use fine-tuned model", value=False)
            sanitize_btn = gr.Button("Sanitize", variant="primary")

        sanitized = gr.Textbox(label="Sanitized output", lines=10)
        banner = gr.Textbox(label="Firewall status", interactive=False)
        mode_note = gr.Textbox(label="Mode", interactive=False)
        findings = gr.Dataframe(
            headers=["type", "masked value", "source", "confidence"],
            label="Findings",
            interactive=False,
        )

        gr.Markdown("## Simulate LLM round-trip")
        round_trip_btn = gr.Button("Simulate LLM round-trip")
        sanitized_prompt = gr.Textbox(label="Sanitized prompt sent to model", lines=5)
        sanitized_response = gr.Textbox(label="Stub LLM response", lines=6)
        restored_response = gr.Textbox(label="Response with originals restored", lines=6)
        audit = gr.File(label="Download audit log (JSON)")

        pii_btn.click(lambda: PII_SAMPLE, outputs=prompt)
        secret_btn.click(secret_sample, outputs=prompt)
        sanitize_btn.click(
            sanitize_ui,
            inputs=[prompt, include_pii, include_secrets, use_model],
            outputs=[sanitized, banner, findings, mode_note, state, audit],
        )
        round_trip_btn.click(
            round_trip_ui,
            inputs=state,
            outputs=[sanitized_prompt, sanitized_response, restored_response],
        )

    return demo


if __name__ == "__main__":
    build_app().launch()

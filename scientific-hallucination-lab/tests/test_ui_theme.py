"""Tests for src/ui_theme.py (pure HTML builders; no streamlit needed)."""

from src.ui_theme import claim_card_html, header_html, risk_meter_html, verdict_kind


def test_verdict_kind_always_has_text_label():
    assert verdict_kind("SUPPORTS")["text"] == "Supports"
    assert verdict_kind("REFUTES")["text"] == "Refutes"
    assert verdict_kind("NOT_ENOUGH_INFO")["text"] == "Not enough info"
    assert verdict_kind(None)["text"] == "Not enough info"
    assert verdict_kind("SUPPORTS", out_of_scope=True)["text"] == "Out of scope"


def test_risk_meter_orbs_follow_score_and_clamp():
    assert risk_meter_html(0.5, "MODERATE", "REVISE_REQUIRED").count('hk-orb on') == 4
    assert risk_meter_html(0.0, "LOW", "ACCEPT").count('hk-orb on') == 0
    assert risk_meter_html(7.0, "HIGH", "REVISE_REQUIRED").count('hk-orb on') == 8
    assert "Revise required" in risk_meter_html(0.9, "HIGH", "REVISE_REQUIRED")


def test_claim_card_escapes_html():
    c = {"claim_text": "<script>alert(1)</script>", "predicted_label": "REFUTES", "confidence": 0.88,
         "retrieved_documents": [{"doc_id": 1, "title": "<b>T</b>", "selected_passage": "a < b & c"}]}
    out = claim_card_html(c)
    assert "<script>" not in out and "&lt;script&gt;" in out and "&lt;b&gt;T" in out and "a &lt; b &amp; c" in out
    assert "88%" in out and "Refutes" in out


def test_claim_card_out_of_scope_has_no_evidence_or_confidence():
    out = claim_card_html({"claim_text": "Quicksort", "predicted_label": "NOT_ENOUGH_INFO", "out_of_scope": True})
    assert "Out of scope" in out and "oos" in out and "Verifier confidence" not in out


def test_claim_card_without_docs_says_coverage_gap():
    out = claim_card_html({"claim_text": "x", "predicted_label": "NOT_ENOUGH_INFO", "confidence": 0.3, "retrieved_documents": []})
    assert "coverage gap" in out


def test_self_confidence_flag_only_when_present_and_marked_experimental():
    c = {"claim_text": "x", "predicted_label": "NOT_ENOUGH_INFO", "confidence": 0.3, "retrieved_documents": []}
    assert "Experimental" not in claim_card_html(c)
    flagged = claim_card_html(c, {"self_confidence": 91.0, "confident_but_unsupported": True})
    assert "Confident but unsupported" in flagged and "91" in flagged and "Experimental" in flagged
    plain = claim_card_html(c, {"self_confidence": 40.0, "confident_but_unsupported": False})
    assert "Confident but unsupported" not in plain and "experimental" in plain


def test_header_contains_title_and_escapes():
    assert "Lab &amp; Co" in header_html("Lab & Co", "sub") and "<svg" in header_html("t", "s")

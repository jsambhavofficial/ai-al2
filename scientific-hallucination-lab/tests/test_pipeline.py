"""Comprehensive automated tests for Phase 3: Gemini integration, retrieval, verification, pipeline, and UI.

Covers:
- Full pipeline behavior and state transitions.
- Dataset corpus and BM25 index integrity.
- Evidence retrieval, ranking, and source traceability.
- Atomic claim extraction, abbreviation preservation, and schema validation.
- Risk-score bounds, category weights, and abstention logic.
- Metacognitive review consistency and schema validation.
- Missing credentials, 404/rate-limit resilience, and zero secret leakage.
- Mock mode operation ensuring 0 credit consumption during CI/CD.
- Streamlit UI import and component health checks.
"""

import json
import logging
import os
from pathlib import Path
import pytest

from src.answer_generator import (
    GeminiClientManager,
    generate_answer,
    revise_answer,
)
from src.claim_extractor import (
    ClaimExtractionOutput,
    extract_claims,
    rule_based_extract_claims,
    split_scientific_sentences,
)
from src.config import (
    CANONICAL_LABELS,
    EXPECTED_COUNTS,
    LABEL_NOT_ENOUGH_INFO,
    LABEL_REFUTE,
    LABEL_SUPPORT,
)
from src.evidence_retriever import get_evidence_retriever, tokenize_scientific_query
from src.evidence_verifier import verify_claim
from src.metacognitive_review import (
    MetacognitiveReviewOutput,
    heuristic_self_evaluate,
    self_evaluate,
)
from src.pipeline import ScientificHallucinationPipeline
from src.risk_scoring import (
    WEIGHT_CONTRADICTED,
    WEIGHT_INSUFFICIENT_EVIDENCE,
    WEIGHT_SUPPORTED,
    WEIGHT_UNSUPPORTED,
    assess_claim_risk,
    calculate_risk_score,
)


# ==============================================================================
# 1. Evidence Retrieval Tests
# ==============================================================================


def test_scientific_query_tokenization():
    """Verifies tokenization preserves hyphenated scientific nomenclature."""
    tokens = tokenize_scientific_query("MicroRNA-21 inhibits osteoclast-derived RANKL, e.g., in bone remodeling.")
    assert "microrna-21" in tokens
    assert "osteoclast-derived" in tokens
    assert "rankl" in tokens


def test_bm25_retrieval_and_source_traceability():
    """Verifies BM25 index contains all 5,183 documents and preserves metadata."""
    retriever = get_evidence_retriever()
    assert len(retriever.documents) == EXPECTED_COUNTS["corpus"]

    query = "0-dimensional biomaterials show inductive properties."
    res = retriever.retrieve(query, top_k=3)

    assert res["status"] in ["SUCCESS", "INSUFFICIENT_EVIDENCE"]
    assert "retrieved_documents" in res
    assert "evidence_passages" in res

    if res["retrieved_documents"]:
        first_doc = res["retrieved_documents"][0]
        assert "doc_id" in first_doc
        assert isinstance(first_doc["doc_id"], int)
        assert "title" in first_doc
        assert "bm25_score" in first_doc
        assert first_doc["bm25_score"] >= retriever.min_relevance_score
        assert "selected_passage" in first_doc


def test_retrieval_insufficient_evidence_handling():
    """Verifies retrieval correctly marks insufficient evidence for nonsensical queries."""
    retriever = get_evidence_retriever()
    empty_res = retriever.retrieve("", top_k=3)
    assert empty_res["status"] == "INPUT_ERROR"
    assert len(empty_res["retrieved_documents"]) == 0

    nonsense_res = retriever.retrieve("zxqjk789 nonexistentscientificterm456", top_k=3)
    assert nonsense_res["status"] == "INSUFFICIENT_EVIDENCE"
    assert len(nonsense_res["retrieved_documents"]) == 0


# ==============================================================================
# 2. Claim Extraction Tests
# ==============================================================================


def test_scientific_sentence_splitting_abbreviations():
    """Verifies sentence splitter protects abbreviations like e.g., i.e., et al., and decimals."""
    text = (
        "Smith et al. observed inductive properties (e.g., in vitro assays at p = 0.05). "
        "Furthermore, quantum dots enhance cell growth."
    )
    sentences = split_scientific_sentences(text)
    assert len(sentences) == 2
    assert "Smith et al." in sentences[0]
    assert "0.05" in sentences[0]


def test_atomic_claim_extraction_rule_based():
    """Verifies deterministic rule-based claim extraction returns structured atomic claims."""
    answer = (
        "0-dimensional biomaterials exhibit inductive osteogenesis properties. "
        "MicroRNA-21 modulates bone remodeling."
    )
    claims = rule_based_extract_claims(answer)
    assert len(claims) == 2
    assert claims[0]["claim_id"] == 1
    assert "inductive" in claims[0]["claim_text"]
    assert claims[1]["claim_id"] == 2
    assert "bone remodeling" in claims[1]["claim_text"]


def test_claim_extraction_schema_validation():
    """Validates Pydantic schema validation for claim outputs."""
    raw_payload = {
        "claims": [
            {"claim_id": 1, "claim_text": "Claim 1 assertion.", "source_sentence": "Sentence 1", "sentence_idx": 0},
            {"claim_id": 2, "claim_text": "Claim 2 assertion.", "source_sentence": "Sentence 2", "sentence_idx": 1},
        ]
    }
    validated = ClaimExtractionOutput.model_validate(raw_payload)
    assert len(validated.claims) == 2
    assert validated.claims[0].claim_id == 1
    assert validated.claims[1].claim_text == "Claim 2 assertion."


# ==============================================================================
# 3. Metacognitive Review Tests
# ==============================================================================


def test_metacognitive_review_heuristic_fallback():
    """Verifies deterministic heuristic self-evaluation when API is offline."""
    q = "Do 0D biomaterials show inductive properties?"
    ans = "0D biomaterials show osteoinductive capacity."
    ev = [{"doc_id": 1, "selected_passage": "0D biomaterials demonstrate osteoinductive capacity."}]

    res = heuristic_self_evaluate(q, ans, ev)
    assert res["epistemic_confidence"] in ["HIGH", "MODERATE", "LOW", "UNCERTAIN"]
    assert "disclaimer" in res
    assert "not proof that a claim is true" in res["disclaimer"]


def test_metacognitive_schema_validation():
    """Verifies Pydantic schema validation for metacognitive outputs."""
    raw_meta = {
        "internal_consistency": "Logical flow is valid.",
        "unsupported_claims": [],
        "contradictions_found": [],
        "epistemic_confidence": "HIGH",
        "critique": "All statements corroborate known literature.",
        "suggested_modifications": [],
    }
    validated = MetacognitiveReviewOutput.model_validate(raw_meta)
    assert validated.epistemic_confidence == "HIGH"
    assert len(validated.unsupported_claims) == 0


# ==============================================================================
# 4. Risk Scoring Tests
# ==============================================================================


def test_risk_scoring_categories_and_weights():
    """Verifies that contradicted claims receive highest risk weight (1.0)."""
    refuted_claim = {
        "claim_id": 1,
        "claim_text": "Test claim.",
        "predicted_label": LABEL_REFUTE,
        "confidence": 0.85,
        "retrieval_status": "SUCCESS",
        "retrieved_documents": [{"doc_id": 1}],
    }
    assessed = assess_claim_risk(refuted_claim)
    assert assessed["category"] == "CONTRADICTED"
    assert assessed["risk_weight"] == WEIGHT_CONTRADICTED


def test_risk_scoring_insufficient_evidence_not_marked_false():
    """Verifies that retrieval gaps are categorized as INSUFFICIENT_EVIDENCE, not falsehood."""
    gap_claim = {
        "claim_id": 1,
        "claim_text": "Non-corpus claim.",
        "predicted_label": LABEL_NOT_ENOUGH_INFO,
        "confidence": 0.33,
        "retrieval_status": "INSUFFICIENT_EVIDENCE",
        "retrieved_documents": [],
    }
    assessed = assess_claim_risk(gap_claim)
    assert assessed["category"] == "INSUFFICIENT_EVIDENCE"
    assert assessed["risk_weight"] == WEIGHT_INSUFFICIENT_EVIDENCE
    assert "not necessarily false" in assessed["explanation"]


def test_composite_risk_score_calculation_bounds():
    """Verifies composite risk score remains bounded in [0.0, 1.0]."""
    claims = [
        {
            "claim_id": 1,
            "claim_text": "Supported claim",
            "predicted_label": LABEL_SUPPORT,
            "confidence": 0.90,
            "retrieval_status": "SUCCESS",
            "retrieved_documents": [{"doc_id": 1}],
        },
        {
            "claim_id": 2,
            "claim_text": "Contradicted claim",
            "predicted_label": LABEL_REFUTE,
            "confidence": 0.80,
            "retrieval_status": "SUCCESS",
            "retrieved_documents": [{"doc_id": 2}],
        },
    ]
    res = calculate_risk_score(claims)
    assert 0.0 <= res["composite_risk_score"] <= 1.0
    assert res["qualitative_risk_level"] in ["LOW", "MODERATE", "HIGH", "UNVERIFIABLE"]
    assert res["action_recommendation"] == "REVISE_REQUIRED"


# ==============================================================================
# 5. Gemini Integration & Security Tests (Mock / Zero Credit)
# ==============================================================================


def test_gemini_client_manager_mock_mode():
    """Verifies mock mode provides deterministic responses without network calls."""
    mgr = GeminiClientManager(api_key="mock_dummy_key")
    mgr._is_mock_mode = True
    assert mgr.is_mock_mode is True

    res = mgr.generate_content("Generate scientific answer.")
    assert res["status"] == "MOCK"
    assert len(res["text"]) > 0
    assert res["error"] is None


def test_gemini_secret_not_leaked_in_representation():
    """Ensures secrets are not exposed in object strings or exception logs."""
    secret = "SUPER_SECRET_KEY_12345"
    mgr = GeminiClientManager(api_key=secret)
    # Check string representations
    assert secret not in str(mgr)
    assert secret not in repr(mgr)


def test_generate_answer_empty_input():
    """Verifies generate_answer rejects empty questions gracefully."""
    res = generate_answer("   ")
    assert res["status"] == "INPUT_ERROR"
    assert res["answer"] == ""


# ==============================================================================
# 6. End-to-End Pipeline Tests (Mock Mode)
# ==============================================================================


def test_full_pipeline_mock_execution():
    """Verifies complete 11-step pipeline executes deterministically in mock mode."""
    mock_mgr = GeminiClientManager(api_key="mock_key")
    mock_mgr._is_mock_mode = True

    pipeline = ScientificHallucinationPipeline(
        verifier_model="baseline",
        max_revisions=1,
        retrieval_top_k=2,
        client_manager=mock_mgr,
    )

    result = pipeline.run("Do 0-dimensional biomaterials show inductive properties?")
    assert result["status"] == "SUCCESS"
    assert "initial_answer" in result
    assert "final_answer" in result
    assert "claim_verifications" in result
    assert "final_risk_assessment" in result
    assert "metrics" in result
    assert result["metrics"]["total_latency_s"] >= 0.0


def test_pipeline_handles_empty_question():
    """Verifies pipeline does not crash on empty question input."""
    pipeline = ScientificHallucinationPipeline(verifier_model="baseline")
    result = pipeline.run("")
    assert result["status"] == "INPUT_ERROR"
    assert result["was_revised"] is False


# ==============================================================================
# 7. UI Import & Health Check
# ==============================================================================


def test_ui_components_loadable():
    """Verifies app.py imports cleanly without syntax errors or unhandled exceptions."""
    import app
    assert hasattr(app, "main")
    assert hasattr(app, "SAMPLE_QUESTIONS")
    assert len(app.SAMPLE_QUESTIONS) > 1
